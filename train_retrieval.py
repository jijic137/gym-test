import torch
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
import json
import pandas as pd
import os
from typing import Dict, List, Any
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

# 仅保留数据/变换相关导入
from massspecgym.data import RetrievalDataset, MassSpecDataModule
from massspecgym.data.transforms import SpecTokenizer, MolFingerprinter

# -------------------------- 配置参数 --------------------------
LOCAL_DATASET_PTH = "/home/ubuntuzjh/gym-test/data/massspecgym_农药化合物筛选结果.tsv"
CANDIDATES_PTH = "./gym_retrieval_candidates.json"         
FP_SIZE = 4096                                         
N_PEAKS = 60  # 仅用于SpecTokenizer，实际维度动态获取
BATCH_SIZE = 128                                        
NUM_WORKERS = 0                                         
MAX_EPOCHS = 10                                        
ACCELERATOR = "gpu" if torch.cuda.is_available() else "cpu"
DEVICES = -1 if torch.cuda.is_available() else 1        
# -------------------------------------------------------------

# 1. 手动实现CosSimLoss
class CosSimLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_norm = F.normalize(pred, p=2, dim=-1)
        target_norm = F.normalize(target, p=2, dim=-1)
        cos_sim = (pred_norm * target_norm).sum(dim=-1)
        loss = 1 - cos_sim
        return loss.mean()

# 2. 动态维度的FingerprintFFN模型
class FingerprintFFN(pl.LightningModule):
    """动态适配输入维度的分子指纹检索模型"""
    def __init__(
        self,
        input_dim: int,  # 动态传入实际的spec展平维度
        hidden_dim: int = 128,
        num_layers: int = 3,
        out_dim: int = FP_SIZE,
        dropout: float = 0.1,
        lr: float = 1e-3
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # 构建MLP（输入维度动态适配）
        layers = []
        prev_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, out_dim))
        self.ffn = nn.Sequential(*layers)
        
        self.loss_fn = CosSimLoss()
        self.lr = lr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：自动展平所有维度（除batch）"""
        # 核心修复：动态展平 → 不管spec是(60,2)还是(61,2)，都展平为一维
        x_flat = x.flatten(start_dim=1)  # (B, *) → (B, input_dim)
        fp_pred = self.ffn(x_flat)
        return fp_pred

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        spec = batch["spec"]
        mol_target = batch["mol"]
        
        fp_pred = self(spec)
        loss = self.loss_fn(fp_pred, mol_target)
        
        self.log("train_loss", loss, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        spec = batch["spec"]
        mol_target = batch["mol"]
        fp_pred = self(spec)
        loss = self.loss_fn(fp_pred, mol_target)
        
        pred_norm = F.normalize(fp_pred, p=2, dim=-1)
        target_norm = F.normalize(mol_target, p=2, dim=-1)
        cos_sim = (pred_norm * target_norm).sum(dim=-1).mean()
        
        self.log("val_loss", loss, prog_bar=True, logger=True)
        self.log("val_cos_sim", cos_sim, prog_bar=True, logger=True)

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        spec = batch["spec"]
        mol_target = batch["mol"]
        fp_pred = self(spec)
        loss = self.loss_fn(fp_pred, mol_target)
        
        pred_norm = F.normalize(fp_pred, p=2, dim=-1)
        target_norm = F.normalize(mol_target, p=2, dim=-1)
        cos_sim = (pred_norm * target_norm).sum(dim=-1).mean()
        
        # 简化的top-1准确率计算
        candidates = batch["candidates"]
        batch_size = spec.shape[0]
        correct = 0
        for i in range(batch_size):
            pred_i = pred_norm[i:i+1]
            cand_i = candidates[i]
            cand_i_norm = F.normalize(cand_i, p=2, dim=-1)
            sim = (pred_i @ cand_i_norm.T).squeeze()
            correct += 1 if sim.max() > 0.8 else 0
        
        self.log("test_loss", loss, logger=True)
        self.log("test_cos_sim", cos_sim, logger=True)
        self.log("test_acc@1", correct / batch_size, logger=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

# 3. 数据处理函数
def check_candidates_match(dataset_pth: str, candidates_pth: str) -> str:
    if not os.path.exists(candidates_pth):
        raise FileNotFoundError(f"❌ 候选集文件不存在！路径：{candidates_pth}")
    with open(candidates_pth, "r", encoding="utf-8") as f:
        candidates = json.load(f)
    cand_smiles = set(candidates.keys())
    print(f"✅ 加载候选集完成，包含 {len(cand_smiles)} 个分子的候选列表")

    df = pd.read_csv(dataset_pth, sep="\t", encoding="utf-8")
    original_size = len(df)
    df = df[df["smiles"].isin(cand_smiles)].reset_index(drop=True)
    filtered_size = len(df)
    print(f"🔍 数据集过滤：原始 {original_size} 条 → 匹配候选集 {filtered_size} 条")

    filtered_dataset_pth = dataset_pth.replace(".tsv", "_filtered.tsv")
    df.to_csv(filtered_dataset_pth, sep="\t", index=False, encoding="utf-8")
    print(f"📁 过滤后数据集保存至：{filtered_dataset_pth}")
    print(f"📊 过滤后数据拆分分布：")
    print(df["fold"].value_counts())
    return filtered_dataset_pth

def init_retrieval_dataset(
    dataset_pth: str,
    candidates_pth: str,
    n_peaks: int = 60,
    fp_size: int = 4096
) -> RetrievalDataset:
    filtered_dataset_pth = check_candidates_match(dataset_pth, candidates_pth)
    spec_transform = SpecTokenizer(n_peaks=n_peaks)
    mol_transform = MolFingerprinter(fp_size=fp_size)

    dataset = RetrievalDataset(
        pth=filtered_dataset_pth,
        candidates_pth=candidates_pth,
        spec_transform=spec_transform,
        mol_transform=mol_transform
    )
    print(f"✅ 检索数据集初始化完成，最终样本数: {len(dataset)}")
    
    # 核心修复：打印并获取实际的spec维度
    sample = dataset[0]
    spec_shape = sample["spec"].shape
    input_dim = np.prod(spec_shape)  # 计算展平后的维度（如61×2=122）
    print(f"📏 实际spec维度：{spec_shape} → 展平后输入维度：{input_dim}")
    
    return dataset, input_dim

class MassSpecSubset(Dataset):
    def __init__(self, dataset: RetrievalDataset, fold: str):
        self.dataset = dataset
        self.indices = self.dataset.metadata[self.dataset.metadata["fold"] == fold].index.tolist()
        self.fold = fold
        print(f"📋 生成{fold}子集，包含 {len(self.indices)} 个样本")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        original_idx = self.indices[idx]
        return self.dataset[original_idx]

def custom_collate_fn(batch: List[Dict[str, Any]], dataset: RetrievalDataset) -> Dict[str, Any]:
    collated_batch = {}
    batch_size = len(batch)
    
    # 保留spec原始维度，由模型动态展平
    spec_list = [torch.from_numpy(item["spec"]).float() if isinstance(item["spec"], np.ndarray) else item["spec"] for item in batch]
    collated_batch["spec"] = torch.stack(spec_list)
    
    mol_list = [torch.from_numpy(item["mol"]).float() if isinstance(item["mol"], np.ndarray) else item["mol"] for item in batch]
    collated_batch["mol"] = torch.stack(mol_list)
    
    collated_batch["smiles"] = [item["smiles"] for item in batch]
    
    # batch_ptr仅用于兼容，维度不影响模型（模型已动态展平）
    batch_ptr = torch.arange(0, (batch_size + 1) * N_PEAKS, N_PEAKS, dtype=torch.int64)
    collated_batch["batch_ptr"] = batch_ptr
    
    # 注入candidates
    candidates_list = []
    for sample in batch:
        smiles = sample["smiles"]
        cand_smiles = dataset.candidates[smiles]
        cand_mols = []
        for s in cand_smiles:
            fp_np = dataset.mol_transform(s)
            fp_tensor = torch.from_numpy(fp_np).float()
            cand_mols.append(fp_tensor)
        candidates_list.append(torch.stack(cand_mols))
    collated_batch["candidates"] = torch.stack(candidates_list)
    
    return collated_batch

def init_data_module(
    dataset: RetrievalDataset,
    batch_size: int = 16,
    num_workers: int = 4
) -> MassSpecDataModule:
    data_module = MassSpecDataModule(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    def _get_dataloader(fold: str) -> DataLoader:
        subset = MassSpecSubset(dataset, fold)
        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=(fold == "train"),
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=lambda b: custom_collate_fn(b, dataset)
        )
    
    data_module.train_dataloader = lambda: _get_dataloader("train")
    data_module.val_dataloader = lambda: _get_dataloader("val")
    data_module.test_dataloader = lambda: _get_dataloader("test")
    
    return data_module

# 4. 训练主函数
def train_retrieval_model():
    # 初始化数据集 + 获取实际输入维度
    dataset, input_dim = init_retrieval_dataset(
        dataset_pth=LOCAL_DATASET_PTH,
        candidates_pth=CANDIDATES_PTH,
        n_peaks=N_PEAKS,
        fp_size=FP_SIZE
    )

    # 初始化数据模块
    data_module = init_data_module(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )

    # 初始化模型（传入动态获取的输入维度）
    model = FingerprintFFN(
        input_dim=input_dim,  # 关键：使用实际的展平维度（如122）
        hidden_dim=128,
        num_layers=3,
        out_dim=FP_SIZE,
        dropout=0.1,
        lr=1e-3
    )
    print(f"✅ 模型初始化完成，输入维度={input_dim}，输出维度={FP_SIZE}")

    # 配置检查点
    checkpoint_callback = ModelCheckpoint(
        dirpath="./retrieval_checkpoints",
        save_top_k=1,
        monitor="val_cos_sim",
        mode="max",
        filename="fingerprint_ffn_best"
    )

    # 初始化训练器
    trainer = Trainer(
        accelerator=ACCELERATOR,
        devices=DEVICES,
        max_epochs=MAX_EPOCHS,
        callbacks=[checkpoint_callback],
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        num_sanity_val_steps=0
    )

    # 训练+测试
    print(f"\n🚀 开始训练模型（动态适配维度）...")
    trainer.fit(model, datamodule=data_module)
    print("\n📊 开始测试最优模型...")
    trainer.test(model, datamodule=data_module, ckpt_path="best")

if __name__ == "__main__":
    pl.seed_everything(42, workers=True)
    train_retrieval_model()