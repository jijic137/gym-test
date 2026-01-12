import os
import json
import numpy as np
from tqdm import tqdm
import rdkit
from rdkit import Chem
from rdkit.DataStructs import TanimotoSimilarity
from rdkit.Chem import AllChem

# -------------------------- 配置参数 --------------------------
LOCAL_DATASET_PTH = "/home/ubuntuzjh/gym-test/data/massspecgym_农药化合物筛选结果.csv"  # 你的CSV路径
CANDIDATES_SAVE_PTH = "./gym_retrieval_candidates.json"    
FP_SIZE = 4096                                         
FP_RADIUS = 2                                          
TOP_N_CANDIDATES = 200                                 
SMILES_COL_NAME = "smiles"                            
# -------------------------------------------------------------

def is_valid_smiles(smi: str) -> bool:
    """校验SMILES有效性（适配RDKit解析）"""
    try:
        mol = Chem.MolFromSmiles(smi)
        return mol is not None
    except Exception:
        return False

def generate_morgan_fp(smi: str, fp_size: int = 4096, radius: int = 2):
    """生成Morgan指纹（返回RDKit原生ExplicitBitVect对象，移除版本敏感的类型注解）"""
    mol = Chem.MolFromSmiles(smi)
    # 直接返回RDKit原生指纹对象（核心逻辑不变）
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=fp_size)
    return fp

def load_local_dataset(pth: str, smiles_col: str) -> list:
    """加载本地CSV数据集，提取并过滤有效SMILES"""
    import pandas as pd
    df = pd.read_csv(pth, sep=",", encoding="utf-8-sig")  
    assert smiles_col in df.columns, f"数据集无{smiles_col}列"
    
    # 去重+过滤无效SMILES
    valid_smiles = []
    for smi in df[smiles_col].unique():
        if is_valid_smiles(smi):
            valid_smiles.append(smi)
    print(f"加载并过滤后，有效SMILES数量: {len(valid_smiles)}")
    return valid_smiles

def generate_candidates(
    valid_smiles: list,
    fp_size: int = 4096,
    radius: int = 2,
    top_n: int = 200
) -> dict:
    """生成候选集字典 {查询SMILES: [候选SMILES列表]}"""
    # 1. 批量生成指纹（避免重复计算）
    smiles_to_fp = {}
    print("批量生成Morgan指纹...")
    for smi in tqdm(valid_smiles):
        smiles_to_fp[smi] = generate_morgan_fp(smi, fp_size, radius)
    
    # 2. 为每个分子计算相似度并生成候选
    candidates_dict = {}
    print("计算相似度并生成候选集...")
    for query_smi in tqdm(valid_smiles):
        query_fp = smiles_to_fp[query_smi]
        
        # 计算与所有分子的Tanimoto相似度（参数类型匹配）
        sim_scores = []
        for cand_smi in valid_smiles:
            if query_smi == cand_smi:
                continue
            cand_fp = smiles_to_fp[cand_smi]
            sim = TanimotoSimilarity(query_fp, cand_fp)  # 现在完全兼容
            sim_scores.append((cand_smi, sim))
        
        # 按相似度降序排序，取Top-N
        sim_scores.sort(key=lambda x: x[1], reverse=True)
        top_candidates = [smi for smi, _ in sim_scores[:top_n]]
        
        # 强制加入查询分子本身（MassSpecGym校验要求）
        if query_smi not in top_candidates:
            top_candidates.append(query_smi)
        
        candidates_dict[query_smi] = top_candidates
    
    return candidates_dict

if __name__ == "__main__":
    # 1. 加载本地CSV数据集
    valid_smiles = load_local_dataset(LOCAL_DATASET_PTH, SMILES_COL_NAME)
    
    # 2. 生成候选集
    candidates_dict = generate_candidates(
        valid_smiles,
        fp_size=FP_SIZE,
        radius=FP_RADIUS,
        top_n=TOP_N_CANDIDATES
    )
    
    # 3. 保存候选集（UTF-8编码，适配MassSpecGym读取）
    with open(CANDIDATES_SAVE_PTH, "w", encoding="utf-8") as f:
        json.dump(candidates_dict, f, ensure_ascii=False, indent=2)
    print(f"候选集已保存至: {CANDIDATES_SAVE_PTH}")
    print(f"候选集覆盖分子数: {len(candidates_dict)}")