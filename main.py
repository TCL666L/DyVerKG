import asyncio
import os

from dotenv import load_dotenv

load_dotenv()

import kg_construction.data_generation.data_generation_with_csv as gen_lib
from kg_construction.data_generation.data_manager.csv_manager import CsvManager


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_DOMAIN = os.getenv("TARGET_DOMAIN", "books")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", os.path.join(BASE_DIR, "test_output"))
if not os.path.isabs(OUTPUT_DIR):
    OUTPUT_DIR = os.path.join(BASE_DIR, OUTPUT_DIR)


async def run_pipeline():
    schema_obj = None
    manager = CsvManager(schema_obj, OUTPUT_DIR, TARGET_DOMAIN)
    gen_lib.TARGET_DOMAIN = TARGET_DOMAIN

    print(f"Starting DyVerKG pipeline for domain: {TARGET_DOMAIN}")
    print(f"Output directory: {OUTPUT_DIR}")

    core_types = await gen_lib.step0_generate_types(TARGET_DOMAIN)
    relations = await gen_lib.step1_generate_core_relations(TARGET_DOMAIN)

    if not relations:
        print("No relations were generated. Pipeline stopped.")
        return

    seed_entities = await gen_lib.step2_generate_initial_seeds(manager, relations)

    if not seed_entities:
        print("No seed entities were generated. Pipeline stopped.")
        return

    await gen_lib.step3_dfs_expansion(
        manager,
        seed_entities,
        relations,
        core_domain_types=core_types,
    )


if __name__ == "__main__":
    asyncio.run(run_pipeline())
