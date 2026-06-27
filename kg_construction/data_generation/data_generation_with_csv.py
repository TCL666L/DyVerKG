import json
import re
import asyncio
import ast
import os
import time
import random
import itertools
from typing import List, Any, Set, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as async_tqdm
from tqdm import tqdm

from .data_manager.csv_manager import CsvManager


@dataclass
class RelationSchema:
    name: str
    head_type: str
    tail_type: str
    description: str

    def to_dict(self):
        return {
            "name": self.name,
            "head_type": self.head_type,
            "tail_type": self.tail_type,
            "description": self.description,
        }

    def __hash__(self):
        return hash(self.name)


# API and model configuration. Do not hardcode real keys in source code.
SILICONFLOW_API_KEYS = [
    key.strip()
    for key in os.getenv("SILICONFLOW_API_KEYS", "").split(",")
    if key.strip()
]
SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "")

GENERATOR_MODEL = os.getenv("DEFAULT_GENERATION_MODEL", "deepseek-ai/DeepSeek-V3")
JUDGE_MODEL_A = os.getenv("DEFAULT_JUDGE_MODEL", "Qwen/Qwen2.5-72B-Instruct")
JUDGE_MODEL_B = os.getenv("SECONDARY_JUDGE_MODEL", JUDGE_MODEL_A)

# Task parameters
TARGET_DOMAIN = "Books"
N_CORE_RELATIONS = 7
N_SEEDS_PER_RELATION = 20

# [配置] 深度与容量设置
DFS_DEPTH = 3
MAX_NODES_PER_TREE = 35
PILOT_DEPTH = 3

# [并发控制]
MAX_CONCURRENT_REQUESTS = 2

# ================= 核心：多Key轮询系统 & 并发控制 =================

_api_clients = []
_client_cycle = None
_semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
_write_lock = asyncio.Lock()


def init_api_clients():
    global _api_clients, _client_cycle
    if _api_clients:
        return

    if not SILICONFLOW_API_KEYS:
        raise ValueError("Please set SILICONFLOW_API_KEYS in your environment variables.")
    if not SILICONFLOW_BASE_URL:
        raise ValueError("Please set SILICONFLOW_BASE_URL in your environment variables.")

    print(f"[System] Loaded {len(SILICONFLOW_API_KEYS)} API Keys. Load balancing enabled.")
    for key in SILICONFLOW_API_KEYS:
        _api_clients.append(AsyncOpenAI(api_key=key, base_url=SILICONFLOW_BASE_URL))
    _client_cycle = itertools.cycle(_api_clients)


def get_next_client():
    if not _api_clients: init_api_clients()
    return next(_client_cycle)


@dataclass
class UniversalMetaData:
    raw_data: Dict[str, Any]

    def model_dump(self): return self.raw_data


def create_safe_metadata(user_msg, model_name):
    time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prompt_str = str(user_msg) if user_msg else "Empty Prompt"
    data = {
        "dateTime": time_str,
        "model": model_name,
        "prompt": prompt_str,
        "Prompt": prompt_str,
        "assembled_prompt": prompt_str,
        "prompt_config": {},
        "schema": {}
    }
    return UniversalMetaData(data)


def remove_think_tags(text):
    if not text: return ""
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return cleaned.strip()


async def call_model(model_name, system_msg, user_msg, temperature=0.2):
    """
    异步调用模型，受 MAX_CONCURRENT_REQUESTS 信号量控制
    """
    async with _semaphore:
        max_retries = 15
        for attempt in range(max_retries):
            client = get_next_client()
            try:
                # 异步 sleep
                await asyncio.sleep(random.uniform(0.5, 1.2))

                # 异步调用 API
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg}
                    ],
                    temperature=temperature,
                    stream=False
                )

                # [安全检查] 防止空包
                if not response or not response.choices:
                    raise ValueError(f"Empty Response from {model_name}")

                raw_content = response.choices[0].message.content.strip()
                clean_content = remove_think_tags(raw_content)
                return clean_content, create_safe_metadata(user_msg, model_name)
            except Exception as e:
                error_str = str(e)
                if "403" in error_str or "429" in error_str:
                    await asyncio.sleep(1.0)
                    continue
                else:
                    print(f"   ⚠️ API Error ({model_name}): {e}")
                    await asyncio.sleep(5)
                    continue
        print(f"❌ All keys exhausted for {model_name}.")
        return "", create_safe_metadata("Max retries failed", model_name)


# ================= 工具函数 =================

def parse_llm_list(text):
    if not text: return []
    text = remove_think_tags(text)
    text = text.strip()
    text = re.sub(r"^```(json|python)?", "", text, flags=re.MULTILINE)
    text = re.sub(r"```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except:
        pass
    try:
        return ast.literal_eval(text)
    except:
        pass
    match = re.search(r"(\[.*?\])", text, re.DOTALL)
    if match:
        try:
            return ast.literal_eval(match.group(1))
        except:
            pass
        try:
            return json.loads(match.group(1))
        except:
            pass
    return []


# [判断1] 是否可以存入 CSV (包括日期、数字)
def is_meaningful_entity(entity: str) -> bool:
    if not entity: return False
    s = str(entity).strip()
    if len(s) < 1: return False

    invalid_words = {"none", "n/a", "unknown", "null", "undefined", "various", "others", "object", "string", "int"}
    if s.lower() in invalid_words: return False

    # 允许所有有意义的字符串，包括年份 "1999"
    return True


# [判断2] 是否可以继续扩展 (严禁日期、数字)
def is_expandable_entity(entity: str) -> bool:
    if not is_meaningful_entity(entity): return False
    s = str(entity).strip()

    # 1. 纯年份/数字禁止扩展 (如 "1984", "2023", "500")
    if re.match(r'^[\d\.\-,]+$', s): return False

    # 2. 日期格式禁止扩展 (如 "2023-01-01", "12/05/1990")
    if re.search(r'\d{2,4}[\-\/]\d{1,2}', s): return False

    # 3. 极短字符禁止扩展 (如 "A", "B") - 除非是特定领域术语，否则容易发散
    if len(s) < 2: return False

    return True


# ================= Schema 管理与存储 =================

# [新增] 保存全局 Schema 到 JSON 文件
async def save_global_schema(manager: CsvManager):
    if not GLOBAL_SCHEMA_REGISTRY: return

    schema_data = {
        k: v.to_dict() for k, v in GLOBAL_SCHEMA_REGISTRY.items()
    }

    # 假设 manager 有 output_dir，如果没有就存在当前目录
    output_dir = getattr(manager, 'output_dir', '.')
    file_path = os.path.join(output_dir, "schema_registry.json")

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(schema_data, f, indent=4, ensure_ascii=False)
        # print(f"💾 Schema saved to {file_path}")
    except Exception as e:
        print(f"⚠️ Failed to save schema: {e}")


# [辅助] 将 Schema 对象转为紧凑的描述字符串，供 Prompt 使用
def format_schema_for_prompt(schema_obj_or_dict) -> str:
    if isinstance(schema_obj_or_dict, RelationSchema):
        return f"'{schema_obj_or_dict.name}' (Subject: {schema_obj_or_dict.head_type} -> Object: {schema_obj_or_dict.tail_type})"
    elif isinstance(schema_obj_or_dict, dict):
        return f"'{schema_obj_or_dict.get('name')}' (Subject: {schema_obj_or_dict.get('head_type')} -> Object: {schema_obj_or_dict.get('tail_type')})"
    return str(schema_obj_or_dict)


async def align_and_clean_schema(
        raw_relations: List[RelationSchema],
        root_relation: str,
        global_existing_schema: Dict[str, RelationSchema]
) -> List[RelationSchema]:
    if not raw_relations: return []

    # 准备 Prompt 数据
    existing_desc = [format_schema_for_prompt(s) for s in global_existing_schema.values()]
    new_desc = [format_schema_for_prompt(r) for r in raw_relations]

    # print(f"\n🧹 [Global Alignment] Checking {len(new_desc)} candidates against Global Registry...")

    sys_msg = "You are a Semantic Data Architect. You strictly manage Typed Schemas."

    user_msg = (
        f"Context: Knowledge Graph for '{TARGET_DOMAIN}'.\n"
        f"1. GLOBAL REGISTRY (Standard): {json.dumps(existing_desc)}\n"
        f"2. NEW CANDIDATES: {json.dumps(new_desc)}\n\n"
        f"TASK: Standardize the 'NEW CANDIDATES'.\n\n"
        f"MATCHING RULES (CRITICAL):\n"
        f"1. Semantic Match: If a candidate means the same as a Global term, align it.\n"
        f"2. TYPE MATCH: You can ONLY merge if Subject/Object types are compatible.\n"
        f"   - FAIL: 'book_wins_award' (Book->Award) != 'author_wins_award' (Author->Award)\n"
        f"   - PASS: 'novel_written_by' (Book->Author) == 'book_authored_by' (Book->Author)\n"
        f"3. NAMING: Ensure snake_case format (SubjectType_Verb_ObjectType).\n\n"
        f"OUTPUT: A JSON List of Objects: [{{ \"name\": \"...\", \"head_type\": \"...\", \"tail_type\": \"...\" }}]"
    )

    res, _ = await call_model(GENERATOR_MODEL, sys_msg, user_msg, temperature=0.1)
    cleaned_list = parse_llm_list(res)

    final_schema_list = []
    if cleaned_list and isinstance(cleaned_list, list):
        for item in cleaned_list:
            if isinstance(item, dict) and "name" in item:
                # 重建对象
                s = RelationSchema(
                    name=item["name"].lower().strip(),
                    head_type=item.get("head_type", "Entity"),
                    tail_type=item.get("tail_type", "Entity"),
                    description=""
                )
                final_schema_list.append(s)

        # [新增] 打印 Pass 1 的统计信息
        print(f"✨ Global Alignment Done: {len(raw_relations)} -> {len(final_schema_list)} relations.")
        return final_schema_list
    else:
        print("⚠️ Alignment failed, keeping raw.")
        return raw_relations


async def strict_deduplicate_schema(
        schema_list: List[RelationSchema],
        protected_registry: Dict[str, RelationSchema] = None
) -> List[RelationSchema]:
    if not schema_list or len(schema_list) < 2: return schema_list

    print(f"🪓 [Second Pass] Aggressively merging synonyms in {len(schema_list)} relations...")

    # 序列化输入
    input_desc = [item.to_dict() for item in schema_list]

    # 保护名单逻辑
    protected_instruction = ""
    if protected_registry:
        p_desc = [format_schema_for_prompt(v) for v in protected_registry.values()]
        protected_instruction = (
            f"🚨 PROTECTED CORE SCHEMAS (WHITELIST): {json.dumps(p_desc)}\n"
            f"RULE: If a candidate is a synonym/inverse of a Protected Schema, YOU MUST MERGE it INTO the Protected Schema."
        )

    sys_msg = "You are a strict Ontology Editor. Minimize redundancy while respecting Types."

    # [改进点1] 优先保留白名单
    user_msg = (
        f"Input List: {json.dumps(input_desc)}\n\n"
        f"TASK: Merge synonyms. Keep list unique.\n"
        f"{protected_instruction}\n\n"
        f"MERGE RULES (CRITICAL):\n"
        f"1. SYNONYMS: Merge 'book_has_genre' and 'book_belongs_to_genre' -> They are identical.\n"
        f"2. INVERSE PAIRS (Strict Rule): \n"
        f"   - IF you see 'book_written_by_author' (Book->Author) AND 'author_writes_book' (Author->Book):\n"
        f"   - These are duplicates! Pick ONE canonical direction.\n"
        f"   - PRIORITY 1 (Highest): If one of them is in 'PROTECTED CORE SCHEMAS', KEEP THAT ONE exactly as is. DISCARD the new one.\n"
        f"   - PRIORITY 2: If neither is protected, prefer 'Active Voice' (e.g., 'author_writes_book').\n"
        f"3. TYPE MATCH: Merge 'novel_by' into 'book_by' if semantics align.\n\n"
        f"Output ONLY the final JSON list of objects: [{{ \"name\": \"...\", \"head_type\": \"...\", \"tail_type\": \"...\" }}]"
    )

    res, _ = await call_model(GENERATOR_MODEL, sys_msg, user_msg, temperature=0.1)

    cleaned_list = parse_llm_list(res)
    final_schema_objects = []

    if cleaned_list and isinstance(cleaned_list, list):
        for item in cleaned_list:
            if isinstance(item, dict) and "name" in item:
                # 检查是否命中保护名单 (如果名字一样，直接用保护名单里的定义)
                r_name = item["name"].lower().strip().replace(" ", "_")
                if protected_registry and r_name in protected_registry:
                    final_schema_objects.append(protected_registry[r_name])
                else:
                    # 重建 Schema 对象
                    s = RelationSchema(
                        name=r_name,
                        head_type=item.get("head_type", "Entity"),
                        tail_type=item.get("tail_type", "Entity"),
                        description=""
                    )
                    final_schema_objects.append(s)

        # 简单去重
        seen = set()
        unique_results = []
        for obj in final_schema_objects:
            if obj.name not in seen:
                seen.add(obj.name)
                unique_results.append(obj)

        print(f"✨ Final Deduplication: {len(schema_list)} -> {len(unique_results)} relations.")
        return unique_results
    else:
        return schema_list


async def semantic_normalization_schema(
        schema_list: List[RelationSchema],
        protected_registry: Dict[str, RelationSchema] = None
) -> List[RelationSchema]:
    if not schema_list or len(schema_list) < 2: return schema_list

    print(f"🧬 [Third Pass] Semantic Normalization for {len(schema_list)} relations...")

    # 准备数据：我们需要传完整的字典进去，否则 LLM 无法判断类型
    input_data = [s.to_dict() for s in schema_list]

    # 保护名单只需传名字和类型描述即可
    protected_desc = []
    if protected_registry:
        protected_desc = [f"{k} ({v.head_type}->{v.tail_type})" for k, v in protected_registry.items()]

    system_prompt = "You are a Knowledge Graph Schema Architect."

    # [改进点2] 优先保留白名单
    user_prompt = (
        f"Input Relations: {json.dumps(input_data)}\n\n"
        f"🛡️ PROTECTED SCHEMAS (WHITELIST): {json.dumps(protected_desc)}\n\n"
        f"TASK: Group semantically identical relations into SINGLE canonical relations.\n\n"
        f"AGGRESSIVE DEDUPLICATION RULES:\n"
        f"1. INVERSE RELATIONS (A->B vs B->A):\n"
        f"   - Example: 'book_has_author' (Book->Author) vs 'author_writes_book' (Author->Book).\n"
        f"   - ACTION: These are the SAME fact. You MUST merge them.\n"
        f"   - PRIORITY 1: If one relation is in 'PROTECTED SCHEMAS', YOU MUST CHOOSE THAT ONE as the canonical form. Do not create a new name if a protected one exists.\n"
        f"   - PRIORITY 2: If neither is protected, choose the 'Active Voice' direction.\n"
        f"2. SYNONYMS:\n"
        f"   - Example: 'book_has_genre' vs 'book_belongs_to_genre'. Merge them.\n"
        f"3. COMPATIBILITY:\n"
        f"   - 'novel_written_by' CAN merge with 'book_authored_by'.\n\n"
        f"OUTPUT FORMAT:\n"
        f"Return a JSON Object where KEY is the Standard Relation Name, and VALUE is the 'head_type' and 'tail_type' chosen.\n"
        f"Example: {{ \"author_writes_book\": {{ \"head\": \"Author\", \"tail\": \"Book\", \"merged_from\": [\"book_has_author\", \"writer_penned\"] }} }}"
    )

    try:
        res, _ = await call_model(GENERATOR_MODEL, system_prompt, user_prompt, temperature=0.1)

        cleaned_map = parse_llm_list(res)
        final_schemas = []
        if isinstance(cleaned_map, dict):
            for name, details in cleaned_map.items():
                # 检查 protected
                # 如果 protected_registry 里有这个名字，优先用 registry 里的类型定义
                if protected_registry and name in protected_registry:
                    final_schemas.append(protected_registry[name])
                else:
                    new_schema = RelationSchema(
                        name=name,
                        head_type=details.get("head", "Entity"),
                        tail_type=details.get("tail", "Entity"),
                        description=""
                    )
                    final_schemas.append(new_schema)

        print(f"✨ Semantic Normalization Done: {len(schema_list)} -> {len(final_schemas)} relations.")
        return final_schemas

    except Exception as e:
        print(f"⚠️ Normalization Error: {e}")
        return schema_list


# ================= [新增] 终极全局 Schema 清洗与物理文件合并 =================

async def final_schema_consolidation(manager: CsvManager):
    """
    在所有生成步骤结束后调用。
    功能：
    1. 扫描整个 GLOBAL_SCHEMA_REGISTRY。
    2. 发现互逆关系 (A->B vs B->A) 和同义关系。
    3. 决定保留哪一个。
    4. 自动修改内存中的 Data 和 CSV 文件：
       - 如果合并了互逆关系（如 book_has_author -> author_writes_book），
         需要把原数据的 Source/Target 列对调，并重命名关系。
    """
    print("\n" + "=" * 60)
    print("🧹 [FINAL STAGE] Global Schema Consolidation & Data Merge")
    print("=" * 60)

    if not GLOBAL_SCHEMA_REGISTRY:
        print("⚠️ No schema to consolidate.")
        return

    # 1. 准备数据给 LLM
    all_schemas = [s.to_dict() for s in GLOBAL_SCHEMA_REGISTRY.values()]

    sys_msg = "You are a Data Engineer specializing in Schema Refactoring."
    user_msg = (
        f"Current Full Schema Registry: {json.dumps(all_schemas)}\n\n"
        f"TASK: Identify duplicate or inverse relations that MUST be merged to clean the graph.\n"
        f"CRITICAL: We want a canonical graph. 'book_has_author' and 'author_writes_book' CANNOT coexist.\n\n"
        f"OUTPUT FORMAT (JSON Dict):\n"
        f"{{\n"
        f"  \"relation_to_remove_1\": {{ \"merge_into\": \"canonical_relation_name\", \"flip_direction\": true }},\n"
        f"  \"relation_to_remove_2\": {{ \"merge_into\": \"canonical_relation_name\", \"flip_direction\": false }}\n"
        f"}}\n"
        f"RULES:\n"
        f"1. 'flip_direction': true IF the Source/Target types are swapped (e.g. Book->Author merged into Author->Book).\n"
        f"2. 'flip_direction': false IF it's just a rename (e.g. 'wrote' -> 'author_writes_book').\n"
        f"3. Only output relations that need to be REMOVED/MERGED. Do not output canonical ones as keys.\n"
        f"4. If no merges needed, output {{}}."
    )

    res, _ = await call_model(GENERATOR_MODEL, sys_msg, user_msg, temperature=0.1)
    merge_plan = parse_llm_list(res)

    if not merge_plan or not isinstance(merge_plan, dict):
        print("✅ No merges suggested by LLM. Schema is clean.")
        return

    print(f"📋 Merge Plan Received: {json.dumps(merge_plan, indent=2)}")

    # 2. 执行合并
    keys_to_remove = []

    # 获取输出目录 (用于文件操作)
    base_dir = getattr(manager, '_output_domain_dir', getattr(manager, 'output_dir', None))
    # 如果 manager 没有公开属性，尝试构建
    if not base_dir:
        # Fallback assumption based on typical manager usage
        base_dir = f"test_output/{TARGET_DOMAIN}"

    for bad_rel, action in merge_plan.items():
        canonical = action.get("merge_into")
        flip = action.get("flip_direction", False)

        if bad_rel not in GLOBAL_SCHEMA_REGISTRY: continue
        if canonical not in GLOBAL_SCHEMA_REGISTRY:
            print(f"   ⚠️ Target {canonical} not found, skipping merge for {bad_rel}")
            continue

        # ==============================================================================
        # [核心安全升级] 强制类型检查 (Type-Based Safety Override)
        # 即使 LLM 说要/不要翻转，我们也根据 Schema 定义进行复核
        # ==============================================================================
        bad_schema = GLOBAL_SCHEMA_REGISTRY[bad_rel]
        can_schema = GLOBAL_SCHEMA_REGISTRY[canonical]

        bad_head, bad_tail = bad_schema.head_type.lower(), bad_schema.tail_type.lower()
        can_head, can_tail = can_schema.head_type.lower(), can_schema.tail_type.lower()

        # 判断类型是否一致
        types_match_direct = (bad_head == can_head) and (bad_tail == can_tail)
        types_match_inverse = (bad_head == can_tail) and (bad_tail == can_head)

        # 自动纠正 Flip 逻辑
        if types_match_inverse and not types_match_direct:
            if not flip:
                print(
                    f"      🤖 [Auto-Correction] Schema Types are inverse ({bad_schema.head_type}->{bad_schema.tail_type} vs {can_schema.head_type}->{can_schema.tail_type}). Forcing Flip=True.")
            flip = True
        elif types_match_direct and not types_match_inverse:
            if flip:
                print(f"      🤖 [Auto-Correction] Schema Types are aligned. Forcing Flip=False.")
            flip = False
        else:
            # 如果类型完全对不上，或者两边都对（比如 Person->Person），则信任 LLM 的判断
            pass

        print(f"   🔄 Processing Merge: '{bad_rel}' -> '{canonical}' (Flip: {flip})")

        # -------------------------------------------------------------
        # A. 物理文件操作 (Physical CSV Merge)
        # -------------------------------------------------------------
        file_bad = os.path.join(base_dir, f"{bad_rel}.csv")
        file_canonical = os.path.join(base_dir, f"{canonical}.csv")

        if os.path.exists(file_bad):
            print(f"      📂 File Operation: Merging '{file_bad}' into '{file_canonical}'...")
            try:
                # 读取坏文件
                df_bad = pd.read_csv(file_bad)

                if not df_bad.empty:
                    # 1. 翻转 Source/Target (如果需要)
                    if flip:
                        # 交换 'source' 和 'target' 列的值
                        df_bad['source'], df_bad['target'] = df_bad['target'], df_bad['source']
                        print(f"      ↻ Direction Flipped: Source <-> Target swapped for {len(df_bad)} rows.")

                    # 2. 重命名关系
                    df_bad['name'] = canonical

                    # 3. 读取或创建 Canonical 文件
                    if os.path.exists(file_canonical):
                        df_can = pd.read_csv(file_canonical)
                    else:
                        # 如果目标文件居然不存在（罕见），直接用坏文件的结构
                        df_can = pd.DataFrame(columns=df_bad.columns)

                    # 4. 对齐列名并合并
                    # 确保列顺序一致，避免追加错位
                    common_cols = [c for c in df_can.columns if c in df_bad.columns]
                    df_bad = df_bad[common_cols]

                    df_merged = pd.concat([df_can, df_bad], ignore_index=True)

                    # 5. 去重 (基于 source, target, name)
                    before_len = len(df_merged)
                    # 假设 CSV 包含 source, target, name 列
                    subset_cols = [c for c in ['source', 'target', 'name'] if c in df_merged.columns]
                    if subset_cols:
                        df_merged.drop_duplicates(subset=subset_cols, inplace=True)
                    after_len = len(df_merged)

                    # 6. 保存回 Canonical 文件
                    df_merged.to_csv(file_canonical, index=False)
                    print(
                        f"      ✅ Merged: Total rows {len(df_can)} -> {after_len} (Dropped {before_len - after_len} duplicates).")

                # 7. 物理删除旧文件
                os.remove(file_bad)
                print(f"      🗑️ Deleted obsolete file: {file_bad}")

            except Exception as e:
                print(f"      ❌ File merge failed: {e}")
        else:
            print(f"      ⚠️ Source file '{file_bad}' not found on disk. Skipping file op.")

        # -------------------------------------------------------------
        # B. 内存清理 (Manager Buffer)
        # -------------------------------------------------------------
        if bad_rel in manager._model_list_dict:
            # 清空内存中的旧数据引用，防止意外再写
            manager._model_list_dict[bad_rel] = []

        keys_to_remove.append(bad_rel)

    # 3. 更新 Schema Registry 并删除定义
    for k in keys_to_remove:
        if k in GLOBAL_SCHEMA_REGISTRY:
            del GLOBAL_SCHEMA_REGISTRY[k]
            print(f"   🗑️ Removed schema definition from Registry: {k}")

    # 4. 保存最终 Schema
    await save_global_schema(manager)

    print("✅ Final Consolidation Complete.")


# ================= [核心升级] 修复语法的物理级防偷看验证 =================

class CloudDualJudge:
    async def judge(self, subject, relation, target, schema_definition=None):
        human_rel = relation.replace("_", " ")

        # =========================================================
        # 🟢 CALL 1: 物理隔离盲测 (优化提问语法)
        # =========================================================

        # [优化] 使用更简单的系统提示词，接近 Baseline
        system_msg_retrieval = "You are an assistant for creating knowledge graphs."

        user_msg_retrieval = (
            f"Please complete this factual relationship based on your internal knowledge:\n\n"
            f"Subject: \"{subject}\"\n"
            f"Relation: \"{human_rel}\"\n"
            f"Object: ???\n\n"
            f"Task: List the real-world entity or entities that belong in the 'Object' position.\n"
            f"Constraints:\n"
            f"1. If the Subject is fictional/unknown, strictly output 'Entity Not Found'.\n"
            f"2. Provide SPECIFIC names (e.g. 'To Kill a Mockingbird'), not generic descriptions.\n"
            f"3. If there are multiple answers, list the most famous ones.\n"
            f"Answer:"
        )

        retrieved_fact, _ = await call_model(GENERATOR_MODEL, system_msg_retrieval, user_msg_retrieval, temperature=0.0)

        if "not found" in retrieved_fact.lower() or "does not exist" in retrieved_fact.lower():
            return False

        # =========================================================
        # 🔵 CALL 2: 裁判比对 (保持不变)
        # =========================================================

        system_msg_judge = "You are a semantic equivalence judge."

        type_check_str = ""
        if schema_definition:
            type_check_str = (
                f"CONSTRAINT: The Candidate '{target}' MUST be a type of '{schema_definition.tail_type}'. "
                f"If it is the wrong type (e.g. asking for Book but got Person), Output NO."
            )

        user_msg_judge = (
            f"Task: Verify if the Candidate Answer matches the Ground Truth Fact.\n\n"
            f"Context Triple: ({subject}, {human_rel}, {target})\n\n"
            f"1. Ground Truth (Retrieved from DB): \"{retrieved_fact}\"\n"
            f"2. Candidate Answer (Generated): \"{target}\"\n\n"

            f"{type_check_str}\n\n"

            f"JUDGMENT RULES:\n"
            f"- YES: If the Candidate is semantically included in the Ground Truth.\n"
            f"       (e.g., Ground Truth: 'Harry Potter 1', Candidate: 'Philosopher's Stone' -> YES)\n"
            f"- NO: If they contradict or are unrelated.\n\n"
            f"Verdict (YES/NO):"
        )

        verdict, _ = await call_model(JUDGE_MODEL_A, system_msg_judge, user_msg_judge, temperature=0.0)

        if "YES" in verdict.upper():
            return True
        else:
            return False


_JUDGE = None


# ================= 业务流程 =================

async def run_pipeline(): pass


global_triples_set: Set[tuple] = set()
global_entity_context_map: Dict[str, Set[str]] = {}
GLOBAL_SCHEMA_REGISTRY: Dict[str, RelationSchema] = {}


async def step0_generate_domain_types(domain: str) -> Set[str]:
    print(f"🧠 [Step 0] Brainstorming Core Entity Types for '{domain}'...")
    sys_msg = "You are a Senior Ontology Engineer."
    user_msg = (
        f"Role: You are constructing a high-quality Knowledge Graph for the domain '{domain}'.\n"
        f"Task: Identify 30+ Core Entity Types (Classes) and Data Types that act as nodes in this graph.\n\n"
        f"CATEGORIES TO INCLUDE:\n"
        f"1. CORE ENTITIES: Standard domain classes (e.g., 'Author', 'Book', 'Publisher', 'Award').\n"
        f"2. ATTRIBUTES/DATA TYPES: Concrete, objective fields used as graph nodes.\n"
        f"   - EXAMPLES: 'Date', 'Year', 'Language', 'Country', 'ISBN', 'Genre', 'City'.\n\n"
        f"CATEGORIES TO EXCLUDE (CRITICAL):\n"
        f"1. VAGUE CONCEPTS: 'Theme', 'Mood', 'Atmosphere', 'Style', 'Context'.\n"
        f"2. PARTS/COMPONENTS: 'Chapter', 'Page', 'Index', 'Preface', 'Paragraph'.\n\n"
        f"OUTPUT FORMAT: A single FLAT JSON list of strings. Do NOT use nested objects or keys.\n"
        f"Example: [\"Book\", \"Author\", \"Publisher\", \"Date\", \"ISBN\", \"Country\"]"
    )
    res, _ = await call_model(GENERATOR_MODEL, sys_msg, user_msg, temperature=0.3)
    types_list = parse_llm_list(res)
    if isinstance(types_list, dict):
        flat_list = []
        for key, val in types_list.items():
            if isinstance(val, list):
                flat_list.extend([str(v) for v in val])
        types_list = flat_list
    core_types = set()
    if types_list and isinstance(types_list, list):
        core_types = set(types_list)
    domain_lower = domain.lower()
    if domain_lower.endswith("s"):
        core_types.add(domain_lower[:-1].capitalize())
    else:
        core_types.add(domain.capitalize())
    print(f"✅ Core Domain Types ({len(core_types)}): {list(core_types)}")
    return core_types


async def step1_generate_core_relations(domain: str) -> List[str]:
    init_api_clients()
    print(f"🏗️ [Phase 1] Defining Top {N_CORE_RELATIONS} Typed Relations for '{domain}'...")
    sys_msg = "You are a Senior Ontology Engineer. You define strict, strictly-typed schemas."
    user_msg = (
        f"Task: Define the top {N_CORE_RELATIONS} core relations for the domain '{domain}'.\n\n"
        f"STRICT NAMING CONVENTION:\n"
        f"1. Format: 'SubjectType_Verb_ObjectType' (e.g., 'author_writes_book', 'book_wins_award', 'character_appears_in_book').\n"
        f"2. Ambiguity: Do NOT use generic names like 'wins'. Use 'book_wins_award'.\n\n"
        f"OUTPUT FORMAT (JSON List of Objects):\n"
        f"[\n"
        f"  {{ \"name\": \"author_writes_book\", \"head_type\": \"Author\", \"tail_type\": \"Book\", \"description\": \"...\" }},\n"
        f"  {{ \"name\": \"book_published_by_publisher\", \"head_type\": \"Book\", \"tail_type\": \"Publisher\", \"description\": \"...\" }}\n"
        f"]\n\n"
        f"Requirements:\n"
        f"- Mutually exclusive relations.\n"
        f"- Target entities must be specific instances (Nodes), not literals.\n"
        f"Output ONLY the JSON."
    )
    res, _ = await call_model(GENERATOR_MODEL, sys_msg, user_msg, temperature=0.1)
    raw_list = parse_llm_list(res)
    valid_relations = []
    if raw_list and isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, dict) and "name" in item:
                r_name = item["name"].lower().strip()
                schema = RelationSchema(
                    name=r_name,
                    head_type=item.get("head_type", "Entity"),
                    tail_type=item.get("tail_type", "Entity"),
                    description=item.get("description", "")
                )
                GLOBAL_SCHEMA_REGISTRY[r_name] = schema
                valid_relations.append(r_name)
    print(f"✅ Typed Schemas Generated:")
    for r in valid_relations:
        s = GLOBAL_SCHEMA_REGISTRY[r]
        print(f"   - {s.name} ({s.head_type} -> {s.tail_type})")
    return valid_relations


async def step2_batch_generate_seeds(manager: CsvManager, relations: List[str]) -> Dict[str, List[Tuple[str, str]]]:
    print(f"🌱 [Phase 2] Generating seeds with Type Constraints...")
    seeds_by_relation = {}
    global _JUDGE
    if _JUDGE is None: _JUDGE = CloudDualJudge()

    async def generate_seeds_for_rel(rel_name):
        schema = GLOBAL_SCHEMA_REGISTRY.get(rel_name)
        if not schema: return rel_name, []

        # [优化] 使用更接近 Baseline 的简单句式
        user_msg = (
            f"Generate {N_SEEDS_PER_RELATION} pairs ({schema.head_type}, {schema.tail_type}) with relation \"{schema.name}\".\n"
            f"Domain: {TARGET_DOMAIN}\n\n"
            f"CONSTRAINTS:\n"
            f"1. {schema.head_type} must be the Subject.\n"
            f"2. {schema.tail_type} must be the Object.\n"
            f"3. Use FULL, OFFICIAL Standard English Wikipedia Titles.\n"
            f"   - BAD: 'Harry Potter' (Ambiguous)\n"
            f"   - GOOD: 'Harry Potter and the Philosopher's Stone' (Specific)\n"
            f"Output ONLY the JSON list: [[\"EntityA\", \"EntityB\"], ...]"
        )

        res, meta = await call_model(GENERATOR_MODEL, "Data Generator", user_msg, temperature=0.2)
        pairs = parse_llm_list(res)
        valid_pairs = []
        if pairs and isinstance(pairs, list):
            for item in pairs:
                head, tail = None, None
                try:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        head, tail = str(item[0]), str(item[1])
                except:
                    continue
                if head and tail and is_meaningful_entity(head) and is_meaningful_entity(tail):
                    print(f"🧐 Check Type: {head}({schema.head_type}) -> {tail}({schema.tail_type})...", end="",
                          flush=True)
                    if await _JUDGE.judge(head, rel_name, tail, schema_definition=schema):
                        print("✅")
                        valid_pairs.append((head, tail))
                        triple = (head, rel_name, tail)
                        async with _write_lock:
                            if triple not in global_triples_set:
                                global_triples_set.add(triple)
                                manager.turn_relation_into_entity(json.dumps([{"entity1": head, "entity2": tail}]),
                                                                  rel_name, "entity", meta)
                    else:
                        print("❌")
        return rel_name, valid_pairs

    tasks = [generate_seeds_for_rel(rel) for rel in relations]
    for future in async_tqdm.as_completed(tasks, desc="Seed Generation"):
        rel, valid_pairs = await future
        seeds_by_relation[rel] = valid_pairs
    async with _write_lock:
        manager.write_all_data()
    return seeds_by_relation


async def step3_aligned_dfs_expansion(manager: CsvManager, seeds_map: Dict[str, List[Tuple[str, str]]],
                                      core_domain_types: Set[str] = None):
    print(f"🚀 [Phase 3 & 4] Starting 'Pilot & Fleet' Expansion...")
    global _JUDGE
    if _JUDGE is None: _JUDGE = CloudDualJudge()
    fleet_stats = {"generated": 0, "passed_judge": 0, "final_written": 0}
    if sum(len(v) for v in seeds_map.values()) == 0:
        print("❌ Error: No valid seeds generated.")
        return

    for rel_type, pairs in seeds_map.items():
        if not pairs: continue
        print(f"\n📂 Processing Category: [{rel_type}] ({len(pairs)} seeds)")
        pilot_seeds = pairs[:2]
        raw_schema_set: Set[RelationSchema] = set()
        print(f"   🛸 Pilot Run (Mining Typed Schemas)...")
        pilot_tasks = []
        for seed in pilot_seeds:
            pilot_tasks.append(
                run_dual_expansion(manager, seed, rel_type, constraint_schema=None, max_depth=PILOT_DEPTH,
                                   save_to_csv=False))
        pilot_results = await async_tqdm.gather(*pilot_tasks, desc="Pilot Search")
        for result_tuple in pilot_results:
            if result_tuple and len(result_tuple) >= 1:
                raw_schema_set.update(result_tuple[0])
        current_schema_list = list(raw_schema_set)
        if not current_schema_list:
            print(f"   ⚠️ Pilot found NO new relations. Fallback to original relation: '{rel_type}'")
            original_schema = GLOBAL_SCHEMA_REGISTRY.get(rel_type)
            if original_schema:
                current_schema_list = [original_schema]
            else:
                current_schema_list = [RelationSchema("related_to", "Entity", "Entity", "Default")]

        print(f"🧹 [Pass 1] Initial Global Alignment...")
        if GLOBAL_SCHEMA_REGISTRY:
            current_schema_list = await align_and_clean_schema(current_schema_list, rel_type, GLOBAL_SCHEMA_REGISTRY)
        print(f"🪓 [Pass 2] Internal Deduplication...")
        current_schema_list = await strict_deduplicate_schema(current_schema_list, GLOBAL_SCHEMA_REGISTRY)
        print(f"🧬 [Pass 3] Semantic Normalization...")
        current_schema_list = await semantic_normalization_schema(current_schema_list, GLOBAL_SCHEMA_REGISTRY)
        print(f"🔒 [Safety Pass 4] Final Re-alignment with Global Registry...")
        current_schema_list = await align_and_clean_schema(current_schema_list, rel_type, GLOBAL_SCHEMA_REGISTRY)

        final_allowed_schemas = []
        if core_domain_types:
            print(f"   ✂️ Pruning Schemas using Dynamic Domain Anchors (STRICT AND MODE)...")
            safe_types = {t.lower() for t in core_domain_types}
            safe_types.update(["book", "work", "novel", "series"])
            for s in current_schema_list:
                h_type = s.head_type.lower()
                t_type = s.tail_type.lower()
                is_head_safe = any(safe in h_type for safe in safe_types)
                is_tail_safe = any(safe in t_type for safe in safe_types)
                if is_head_safe or is_tail_safe:
                    final_allowed_schemas.append(s)
                else:
                    print(f"      🗑️ Dropped Out-of-Bound Relation: {s.name} ({s.head_type} -> {s.tail_type})")
        else:
            final_allowed_schemas = current_schema_list

        if not final_allowed_schemas:
            print("      ⚠️ All schemas pruned! Skipping Fleet Run to avoid hallucination.")
            continue
        print(f"✨ Domain Pruning Stats: {len(current_schema_list)} -> {len(final_allowed_schemas)} relations.")
        for s in final_allowed_schemas:
            GLOBAL_SCHEMA_REGISTRY[s.name] = s
        await save_global_schema(manager)
        final_schema_names = [s.name for s in final_allowed_schemas]
        print(f"   📜 Final Typed Schema: {final_schema_names}")

        if pairs:
            print(f"   🏭 Fleet Run (Production - All {len(pairs)} seeds, Strict Schema, Depth {DFS_DEPTH})...")
            fleet_tasks = []
            for seed in pairs:
                fleet_tasks.append(run_dual_expansion(manager, seed, rel_type, constraint_schema=final_schema_names,
                                                      max_depth=DFS_DEPTH, save_to_csv=True))
            fleet_results = await async_tqdm.gather(*fleet_tasks, desc=f"Fleet: {rel_type}")
            for result_tuple in fleet_results:
                if result_tuple and len(result_tuple) >= 2:
                    f_stat = result_tuple[1]
                    fleet_stats["generated"] += f_stat.get("gen", 0)
                    fleet_stats["passed_judge"] += f_stat.get("judge", 0)
                    fleet_stats["final_written"] += f_stat.get("write", 0)
        async with _write_lock:
            manager.write_all_data()

    # [核心修改] 循环结束后，执行全局清洗和数据合并
    await final_schema_consolidation(manager)

    print("\n" + "=" * 45)
    print(f"📊 [Phase 3 (Fleet) Statistics Report]")
    print(f"   🔹 Original Generated Triples: {fleet_stats['generated']}")
    print(f"   🔹 Passed Dual-Judge:        {fleet_stats['passed_judge']}")
    print(f"   🔹 Final Written (Unique):   {fleet_stats['final_written']}")
    print("=" * 45 + "\n")


async def run_dual_expansion(manager, initial_pair, root_relation_category, constraint_schema: List[str] = None,
                             max_depth=5, save_to_csv=True) -> Tuple[Set[RelationSchema], Dict[str, int]]:
    subj, obj = initial_pair
    all_discovered_schemas: Set[RelationSchema] = set()
    queue = [(subj, 0), (obj, 0)]
    nodes_count = 0
    local_stats = {"gen": 0, "judge": 0, "write": 0}
    local_visited_entities = {subj, obj}
    valid_schema_map = {}
    if constraint_schema:
        for r_name in constraint_schema:
            if r_name in GLOBAL_SCHEMA_REGISTRY:
                valid_schema_map[r_name] = GLOBAL_SCHEMA_REGISTRY[r_name]

    while queue and nodes_count < MAX_NODES_PER_TREE:
        curr_entity, depth = queue.pop(0)
        if not is_expandable_entity(curr_entity): continue
        if depth >= max_depth: continue
        if save_to_csv:
            if curr_entity in global_entity_context_map:
                if root_relation_category in global_entity_context_map[curr_entity]:
                    continue
            if curr_entity not in global_entity_context_map:
                global_entity_context_map[curr_entity] = set()
            global_entity_context_map[curr_entity].add(root_relation_category)
        nodes_count += 1
        if save_to_csv:
            print(f"✨", end="", flush=True)
        else:
            print(f"🔍", end="", flush=True)

        wiki_req = (
            "Entities MUST be specific Standard English Wikipedia Titles.\n"
            "Target entities must be NOTABLE real-world entities (likely to have a Wikidata ID).\n"
            "GRANULARITY RULES (CRITICAL FOR WIKIDATA ALIGNMENT):\n"
            "1. USE FULL TITLES: e.g., 'The Lord of the Rings: The Fellowship of the Ring' (NOT just 'The Lord of the Rings').\n"
            "2. NO ABBREVIATIONS: Use 'United States' (NOT 'USA'), 'J.R.R. Tolkien' (NOT 'Tolkien').\n"
            "3. SPECIFIC INSTANCES: Do not use generic categories. If the relation is 'has_genre', use specific genres like 'Cyberpunk' or 'Southern Gothic', not just 'Fiction'.\n"
        )

        if constraint_schema is None:
            user_msg = (
                f"Entity: '{curr_entity}'\n"
                f"Domain: '{TARGET_DOMAIN}'\n"
                f"Task: Discover 5 NEW, specific relations involving '{curr_entity}'.\n"
                f"{wiki_req}\n\n"
                f"⚠️ IMPORTANT: For every relation you find, you MUST infer the abstract Entity Type.\n"
                f"   - If you find 'J.K. Rowling', Type is 'Author'.\n"
                f"   - If you find 'London', Type is 'City'.\n\n"
                f"NAMING CONVENTION: Use 'SubjectType_Verb_ObjectType' (e.g., 'author_writes_book').\n\n"
                f"OUTPUT FORMAT (JSON List of Objects):\n"
                f"[\n"
                f"  {{\n"
                f"    \"subject\": \"Name of Subject Entity\",\n"
                f"    \"relation\": \"author_writes_book\",\n"
                f"    \"object\": \"Name of Object Entity\",\n"
                f"    \"head_type\": \"Author\",\n"
                f"    \"tail_type\": \"Book\"\n"
                f"  }}, ...\n"
                f"]"
            )
            mode_tag = "Miner"
        else:
            allowed_info = []
            for s in valid_schema_map.values():
                allowed_info.append(f"- '{s.name}': {s.head_type} -> {s.tail_type}")
            schema_text = "\n".join(allowed_info)

            # [优化] Fleet 模式：加入 One-Shot 示例，并简化指令
            user_msg = (
                f"Entity: '{curr_entity}'\n"
                f"Domain: '{TARGET_DOMAIN}'\n"
                f"Task: Extract UP TO 15 triples using ONLY the Allowed Schema below.\n"
                f"{wiki_req}\n\n"
                f"📖 ALLOWED SCHEMA:\n{schema_text}\n\n"
                f"INSTRUCTIONS:\n"
                f"1. Generate specific facts. Do NOT hallucinate.\n"
                f"2. IMPORTANT: If you cannot find real facts, output fewer items or an empty list.\n"
                f"3. If no facts match the schema, output an empty list [].\n\n"
                f"EXAMPLE OUTPUT:\n"
                f"[[\"The Great Gatsby\", \"author_writes_book\", \"F. Scott Fitzgerald\"], [\"1984\", \"book_published_by\", \"Secker & Warburg\"]]\n\n"
                f"OUTPUT FORMAT (JSON List of Triples):\n"
                f"[[\"Subject\", \"Relation\", \"Object\"], ...]"
            )
            mode_tag = "Extractor"

        res, meta = await call_model(GENERATOR_MODEL, f"Knowledge {mode_tag}", user_msg, temperature=0.5)
        items = parse_llm_list(res)
        if items and isinstance(items, list):
            for item in items:
                try:
                    raw_s, raw_p, raw_o = None, None, None
                    detected_head_type = "Entity"
                    detected_tail_type = "Entity"
                    if isinstance(item, dict):
                        raw_s = item.get("subject") or item.get("entity1")
                        raw_p = item.get("relation")
                        raw_o = item.get("object") or item.get("entity2")
                        detected_head_type = item.get("head_type", "Entity")
                        detected_tail_type = item.get("tail_type", "Entity")
                    elif isinstance(item, (list, tuple)) and len(item) >= 3:
                        raw_s, raw_p, raw_o = item[0], item[1], item[2]
                        if raw_p in valid_schema_map:
                            detected_head_type = valid_schema_map[raw_p].head_type
                            detected_tail_type = valid_schema_map[raw_p].tail_type
                    if not (raw_s and raw_p and raw_o): continue
                    s_node = str(raw_s).strip()
                    p_name = str(raw_p).lower().strip().replace(" ", "_")
                    o_node = str(raw_o).strip()
                    target_node = None
                    if curr_entity.lower() in s_node.lower():
                        s_node = curr_entity
                        target_node = o_node
                    elif curr_entity.lower() in o_node.lower():
                        o_node = curr_entity
                        target_node = s_node
                    else:
                        continue
                    if not is_meaningful_entity(target_node): continue

                    current_schema_obj = valid_schema_map.get(p_name)
                    if not current_schema_obj:
                        current_schema_obj = RelationSchema(p_name, detected_head_type, detected_tail_type, "")
                    local_stats["gen"] += 1
                    schema_to_check = current_schema_obj if constraint_schema else None
                    if not await _JUDGE.judge(s_node, p_name, o_node, schema_definition=schema_to_check):
                        continue
                    local_stats["judge"] += 1

                    if not constraint_schema:
                        all_discovered_schemas.add(current_schema_obj)
                    if save_to_csv:
                        if constraint_schema is not None and p_name not in constraint_schema: continue
                        triple = (s_node, p_name, o_node)
                        async with _write_lock:
                            if triple not in global_triples_set:
                                global_triples_set.add(triple)
                                local_stats["write"] += 1
                                manager.turn_relation_into_entity(json.dumps([{"entity1": s_node, "entity2": o_node}]),
                                                                  p_name, "entity", meta)
                        if is_expandable_entity(target_node) and target_node not in local_visited_entities:
                            local_visited_entities.add(target_node)
                            queue.append((target_node, depth + 1))
                    else:
                        if is_expandable_entity(target_node) and target_node not in local_visited_entities:
                            local_visited_entities.add(target_node)
                            queue.append((target_node, depth + 1))
                except Exception as e:
                    continue
    return all_discovered_schemas, local_stats


# ... (Step 0, Step 1, Step 2, Step 3 definitions match previous snippet) ...
async def step0_generate_types(domain: str) -> Set[str]:
    init_api_clients()
    return await step0_generate_domain_types(domain)


async def step1_generate_schema_relations(domain: str) -> List[str]:
    return await step1_generate_core_relations(domain)


async def step2_generate_initial_seeds(manager: CsvManager, relations: List[str]) -> List[str]:
    global _SAVED_SEEDS_MAP
    _SAVED_SEEDS_MAP = await step2_batch_generate_seeds(manager, relations)
    all_seeds = []
    for pairs in _SAVED_SEEDS_MAP.values():
        for p in pairs: all_seeds.append(p[0])
    print(f"📊 [Phase 2 Summary] Total seeds generated: {len(all_seeds)}")
    return all_seeds


async def step3_dfs_expansion(manager: CsvManager, start_entities: List[str], all_relations: List[str],
                              core_domain_types: Set[str] = None):
    if not _SAVED_SEEDS_MAP: return
    await step3_aligned_dfs_expansion(manager, _SAVED_SEEDS_MAP, core_domain_types)
    print("✅ All Phases Completed Successfully.")


