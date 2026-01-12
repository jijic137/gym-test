import torch
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
import json
import pandas as pd
import os
from typing import Dict, List, Any
from torch.utils.data import Dataset, DataLoader
import numpy as np  # 新增：导入numpy，处理数组转换

# 导入MassSpecGym核心模块
from massspecgym.data import RetrievalDataset, MassSpecDataModule
from massspecgym.data.transforms import SpecTokenizer, MolFingerprinter
from massspecgym.models.retrieval import FingerprintFFNRetrieval, DeepSetsRetrieval

# -------------------------- 配置参数 --------------------------
LOCAL_DATASET_PTH = "/home/ubuntuzjh/gym-test/data/massspecgym_农药化合物筛选结果.tsv"
CANDIDATES_PTH = "./gym_retrieval_candidates.json"         
FP_SIZE = 4096                                         
N_PEAKS = 60                                           
BATCH_SIZE = 16                                         
NUM_WORKERS = 0  # 核心修改：关闭多线程（避免worker进程张量转换问题）
MAX_EPOCHS = 10                                        
ACCELERATOR = "gpu" if torch.cuda.is_available() else "cpu"
DEVICES = -1 if torch.cuda.is_available() else 1        
MODEL_TYPE = "fingerprint_ffn"
# -------------------------------------------------------------

def check_candidates_match(dataset_pth: str, candidates_pth: str) -> str:
    """检查候选集与数据集SMILES匹配性，过滤不匹配样本"""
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
    """初始化检索数据集"""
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
    return dataset

# 定义子集数据集类
class MassSpecSubset(Dataset):
    """根据fold列筛选的MassSpec数据集子集"""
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
    """自定义批量拼接函数（修复numpy/tensor类型不匹配）"""
    collated_batch = {}
    # 1. 拼接核心字段（处理numpy转tensor）
    for key in batch[0].keys():
        if key in ["spec", "mol"]:
            # 先将numpy数组转tensor，再堆叠
            items = [torch.from_numpy(item[key]) if isinstance(item[key], np.ndarray) else item[key] for item in batch]
            collated_batch[key] = torch.stack(items)
        else:
            collated_batch[key] = [item[key] for item in batch]
    
    # 2. 修复候选集：numpy数组转tensor后再堆叠
    candidates_list = []
    for sample in batch:
        smiles = sample["smiles"]
        cand_smiles = dataset.candidates[smiles]
        # 核心修改：将mol_transform返回的numpy数组转成torch.FloatTensor
        cand_mols = []
        for s in cand_smiles:
            fp_np = dataset.mol_transform(s)  # 得到numpy数组
            fp_tensor = torch.from_numpy(fp_np).float()  # 转成浮点张量
            cand_mols.append(fp_tensor)
        # 现在可以正常堆叠张量了
        candidates_list.append(torch.stack(cand_mols))
    
    # 3. 堆叠候选集张量
    collated_batch["candidates"] = torch.stack(candidates_list)
    return collated_batch

def init_data_module(
    dataset: RetrievalDataset,
    batch_size: int = 16,
    num_workers: int = 0  # 关闭多线程，避免worker进程的张量问题
) -> MassSpecDataModule:
    """初始化数据模块（关闭多线程）"""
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
            num_workers=num_workers,  # 设为0，避免多线程的类型问题
            pin_memory=True,
            collate_fn=lambda b: custom_collate_fn(b, dataset)
        )
    
    data_module.train_dataloader = lambda: _get_dataloader("train")
    data_module.val_dataloader = lambda: _get_dataloader("val")
    data_module.test_dataloader = lambda: _get_dataloader("test")
    
    return data_module

def init_retrieval_model(model_type: str, fp_size: int = 4096) -> pl.LightningModule:
    """初始化检索模型"""
    if model_type == "fingerprint_ffn":
        model = FingerprintFFNRetrieval(
            out_channels=fp_size,
            hidden_channels=128,
            num_layers=3,
            dropout=0.1,
            lr=1e-3,
            bootstrap_metrics=True
        )
    elif model_type == "deepsets":
        model = DeepSetsRetrieval(
            out_channels=fp_size,
            hidden_channels=128,
            num_layers_per_mlp=2,
            dropout=0.1,
            lr=1e-3,
            fourier_features=True,
            bootstrap_metrics=True
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    return model

def train_retrieval_model():
    """训练检索模型主流程（解决类型不匹配+多线程问题）"""
    # 1. 初始化数据集
    dataset = init_retrieval_dataset(
        dataset_pth=LOCAL_DATASET_PTH,
        candidates_pth=CANDIDATES_PTH,
        n_peaks=N_PEAKS,
        fp_size=FP_SIZE
    )

    # 2. 初始化数据模块（关闭多线程）
    data_module = init_data_module(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )

    # 3. 初始化模型
    model = init_retrieval_model(MODEL_TYPE, fp_size=FP_SIZE)

    # 4. 配置检查点
    checkpoint_callback = ModelCheckpoint(
        dirpath="./retrieval_checkpoints",
        save_top_k=1,
        monitor="val_cos_sim",
        mode="max",
        filename=f"{MODEL_TYPE}_best"
    )

    # 5. 初始化训练器
    trainer = Trainer(
        accelerator=ACCELERATOR,
        devices=DEVICES,
        max_epochs=MAX_EPOCHS,
        callbacks=[checkpoint_callback],
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        num_sanity_val_steps=0
    )

    # 6. 训练模型
    print(f"\n🚀 开始训练{MODEL_TYPE}模型（解决类型不匹配）...")
    trainer.fit(model, datamodule=data_module)

    # 7. 测试模型
    print("\n📊 开始测试最优模型...")
    trainer.test(model, datamodule=data_module, ckpt_path="best")

if __name__ == "__main__":
    pl.seed_everything(42, workers=True)
    train_retrieval_model()