import datetime
import hashlib
import json
import logging
import os.path
import re
import time
from typing import Dict, Any

import pandas as pd
from pydantic import BaseModel

from .data_storage_models.data_generation_entity import RelationStore, Entity
from .data_storage_models.meta_data import MetaData
from .schema_interface import Schema


# [新增] 替身类：当 RelationStore 校验失败时，用这个类来包装数据
class FallbackStore:
    def __init__(self, data: Dict[str, Any]):
        self.data = data

    def model_dump(self):
        return self.data


def is_string_None(value):
    return value in {"None", "null", None, ""}


class CsvManager:
    """
    The CsvManager class acts as an intermediary layer to manage CSV files generated during the data generation process.
    """

    def __init__(self, schema: Schema, output_dir: str, domain: str):
        self._schema: Schema = schema
        self._domain: str = domain
        self._output_domain_dir = os.path.join(output_dir, domain)
        self._csv_paths = {}
        self._model_list_dict: Dict[str, list[BaseModel]] = {}
        self._model_data = {}

        # [新增] 自动刷盘阈值：每积累多少条数据就写一次磁盘，防止程序崩溃丢失数据
        self.AUTO_SAVE_THRESHOLD = 20

        self.__init_manager_storage__()
        cur_date_time = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
        self.logger = logging.getLogger(f"{__name__}.{domain}")
        self.logger.setLevel(logging.INFO)

        log_file = os.path.join(self._output_domain_dir, f"{cur_date_time}.log")
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(formatter)

        if not self.logger.handlers:
            self.logger.addHandler(file_handler)

        self.logger.info("Manager init.")

    @property
    def schema(self) -> Schema:
        return self._schema

    def __init_manager_storage__(self):
        os.makedirs(self._output_domain_dir, exist_ok=True)
        # 初始化实体 CSV
        if self._schema and self._schema.entities:
            for e in self._schema.entities.keys():
                path = os.path.join(self._output_domain_dir, f"{e}.csv")
                self._csv_paths[e] = path
                self._model_list_dict[e] = []
                self._model_data[e] = 0
                if os.path.exists(path):
                    continue
                else:
                    field = (
                            ["id", "name"]
                            + list(self._schema.get_attribute_for_entity(e).keys())
                            + ["metaData"]
                    )
                    df = pd.DataFrame(columns=field)
                    df.index.name = "index"
                    df.to_csv(path)

        # 初始化关系 CSV
        if self._schema and self._schema.relations:
            for r in self._schema.relations.keys():
                path = os.path.join(self._output_domain_dir, f"{r}.csv")
                self._csv_paths[r] = path
                self._model_list_dict[r] = []
                self._model_data[r] = 0
                if os.path.exists(path):
                    continue
                else:
                    field = ["id", "name", "source", "target", "metaData", "completed"]
                    df = pd.DataFrame(columns=field)
                    df.index.name = "index"
                    df.to_csv(path)

    def _ensure_relation_file_exists(self, relation: str):
        if relation not in self._csv_paths:
            path = os.path.join(self._output_domain_dir, f"{relation}.csv")
            self._csv_paths[relation] = path
            self._model_list_dict[relation] = []
            self._model_data[relation] = 0

            if not os.path.exists(path):
                field = ["id", "name", "source", "target", "metaData", "completed"]
                df = pd.DataFrame(columns=field)
                df.index.name = "index"
                df.to_csv(path)

    def empty_entity_dict(self, entity):
        if entity not in self._model_list_dict:
            # 可能是刚刚 write_data 已经清空过了，或者 entity 不存在
            # 这里的容错可以保留，但为了严谨，我们直接重置为空列表
            self._model_list_dict[entity] = []
            return
        self._model_list_dict[entity] = []

    def turn_relation_into_entity(
            self, response: str, relation: str, item_name: str, metadata
    ):
        """
        Convert generated relations into entities and store them in the CSV files.
        """
        start = time.time()
        count = 0
        data = None

        self._ensure_relation_file_exists(relation)

        try:
            data = json.loads(response)
        except json.decoder.JSONDecodeError as e:
            print("Invalid json format")

        if data is None:
            return

        response = data

        if hasattr(metadata, "model_dump"):
            meta_data = metadata.model_dump()
        elif isinstance(metadata, dict):
            meta_data = metadata
        else:
            meta_data = {"raw_metadata": str(metadata)}

        iterator = []
        if isinstance(response, list):
            iterator = response
        elif isinstance(response, dict):
            iterator = response.values()
        else:
            print(f"Warning: Unknown response format type {type(response)}")
            return

        for v in iterator:
            if not isinstance(v, dict): continue

            source = v.get(f"{item_name}1")
            target = v.get(f"{item_name}2")

            if (not is_string_None(source)) and (not is_string_None(target)):
                relation_model_dict = {
                    "name": relation,
                    "source": source,
                    "target": target,
                    "metaData": meta_data,
                    "completed": False,
                }

                try:
                    relation_model = RelationStore(**relation_model_dict)
                except Exception:
                    if "id" not in relation_model_dict:
                        id_str = f"{source}-{relation}-{target}"
                        relation_model_dict["id"] = hashlib.sha256(id_str.encode()).hexdigest()

                    relation_model = FallbackStore(relation_model_dict)

                self._model_list_dict[relation].append(relation_model)
                self._model_data[relation] += 1
                count += 1

        # [核心修改] 自动存盘检查
        # 如果当前关系的缓存列表超过阈值，立即写入磁盘
        if len(self._model_list_dict[relation]) >= self.AUTO_SAVE_THRESHOLD:
            # print(f"💾 Auto-saving {len(self._model_list_dict[relation])} records for {relation}...")
            self.write_data(relation)

        duration = time.time() - start
        # logging.info(f"Added {count} {relation} s from initial relations, took {duration}")

    def get_generate_more_entities(self, response, secondary_entity, rel, metaData):
        # 此方法在您的新流程中未被主要使用，但也加上安全逻辑
        start = time.time()
        count = 0
        main_entity = self.schema.main_entity if self.schema else "MainEntity"

        expression = r'\d+\.\s+(?:\*\*|["“”])?([^()\*\n]+)(?:\*\*|["”])?(.*)'
        hallucination = [
            "Error", "error", "Mistake", "mistake", "Fictional", "fictional",
            "Hypothetical", "hypothetical", "Uncertain", "uncertain", "None", "none",
        ]
        values = re.findall(expression, response)
        filtered_values = [
            pair[0].strip()
            for pair in values
            if not any(sub in pair[1] for sub in hallucination)
               and pair[0].strip() != "None"
        ]

        self._ensure_relation_file_exists(rel[2])

        if hasattr(metaData, "model_dump"):
            meta_dict = metaData.model_dump()
        elif isinstance(metaData, dict):
            meta_dict = metaData
        else:
            meta_dict = {"raw": str(metaData)}

        for value in filtered_values:
            relation_dict = {
                "name": rel[2],
                "metaData": meta_dict,
                "completed": False,
            }
            if self.schema and rel[0] == main_entity:
                relation_dict["source"] = value
                relation_dict["target"] = secondary_entity
            else:
                relation_dict["source"] = secondary_entity
                relation_dict["target"] = value

            try:
                entity = RelationStore(**relation_dict)
            except Exception:
                if "id" not in relation_dict:
                    src = relation_dict.get("source", "")
                    tgt = relation_dict.get("target", "")
                    nm = relation_dict.get("name", "")
                    id_str = f"{src}-{nm}-{tgt}"
                    relation_dict["id"] = hashlib.sha256(id_str.encode()).hexdigest()
                entity = FallbackStore(relation_dict)

            self._model_list_dict[rel[2]].append(entity)
            self._model_data[rel[2]] += 1
            count += 1

        # 自动存盘
        if len(self._model_list_dict[rel[2]]) >= self.AUTO_SAVE_THRESHOLD:
            self.write_data(rel[2])

        duration = time.time() - start

    def create_entity(self, name: str, metadata: MetaData, attributes=None):
        if hasattr(metadata, "model_dump"):
            meta_dict = metadata.model_dump()
        elif isinstance(metadata, dict):
            meta_dict = metadata
        else:
            meta_dict = {"raw": str(metadata)}

        entity_dict = self.schema.entities if self.schema else {}
        if name not in entity_dict.keys():
            entity_dict_data = {"name": name, "metaData": meta_dict}
            return Entity(**entity_dict_data)
        else:
            schema_attribute_names = self._schema.get_attribute_for_entity(name)
            schema_attribute_dict = {k: None for k in schema_attribute_names.keys()}
            if attributes is None:
                entity_dict_data = {"name": name, "metaData": meta_dict}
                return Entity(**entity_dict_data)
            else:
                for k, v in attributes.items():
                    if k in schema_attribute_dict.keys():
                        schema_attribute_dict[k] = v
                entity_dict_data = {
                    "name": name,
                    "attributes": schema_attribute_dict,
                    "metaData": meta_dict,
                }
                return Entity(**entity_dict_data)

    def create_entity_and_relation_from_schema(self, schema_json: str, metadata):
        # 略，基本逻辑同上
        pass

    def write_all_data(self):
        for k in self._model_list_dict.keys():
            self.write_data(k)

    def write_data(self, entity: str) -> None:
        """
        将缓存的数据写入磁盘 CSV。
        """
        if entity not in self._model_list_dict:
            return

        if len(self._model_list_dict[entity]) > 0:
            start = time.time()
            path = self._csv_paths[entity]

            if os.path.exists(path):
                data = pd.read_csv(path).set_index("index")
            else:
                data = pd.DataFrame()

            cp1 = time.time()
            new_data = pd.DataFrame(
                [x.model_dump() for x in self._model_list_dict[entity]]
            )
            new_data.index.name = "index"

            if not data.empty:
                # 合并旧数据和新数据
                updated_df = pd.merge(
                    data, new_data, on="id", how="outer", suffixes=("", "_new")
                )
                for column in new_data.columns:
                    if column != "id" and column in updated_df.columns:
                        updated_df[column] = updated_df[column].combine_first(
                            updated_df[column + "_new"]
                        )
                        updated_df = updated_df.drop(columns=[column + "_new"])
            else:
                updated_df = new_data

            updated_df = updated_df.drop_duplicates(subset="id")
            updated_df.to_csv(path, index_label="index")

            cp2 = time.time()
            # 写入完成后，务必清空缓存，防止重复写入
            self.empty_entity_dict(entity)
            logging.info(f"Writing data for {entity} completed.")

    @property
    def incomplete_relations(self):
        return {}

    def set_relation_complete(self, relation):
        pass

    def print_data(self):
        for k, v in self._model_data.items():
            print(f"{k}: {v}.")