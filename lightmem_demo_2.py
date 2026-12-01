import os
import argparse
from datetime import datetime
from lightmem.memory.lightmem import LightMemory
from pathlib import Path

LOGS_ROOT = "./logs"
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_LOG_DIR = os.path.join(LOGS_ROOT, RUN_TIMESTAMP)
os.makedirs(RUN_LOG_DIR, exist_ok=True)

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

LLM_MODEL = str(MODELS / "qwen2.5-1.5b")
EMBEDDING_MODEL_PATH = str(MODELS / "all-MiniLM-L6-v2")
LLMLINGUA_MODEL_PATH = str(
    MODELS / "llmlingua-2-bert-base-multilingual-cased-meetingbank"
)

os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".tiktoken-cache"))
config_dict = {
    "pre_compress": True,
    "pre_compressor": {
        "model_name": "llmlingua-2",
        "configs": {
            "llmlingua_config": {
                "model_name": LLMLINGUA_MODEL_PATH,
                "device_map": "cpu",
                "use_llmlingua2": True,
            },
        }
    },
    "topic_segment": True,
    "precomp_topic_shared": True,
    "topic_segmenter": {
        "model_name": "llmlingua-2",
    },
    "messages_use": "user_only",
    "metadata_generate": True,
    "text_summary": True,
    "memory_manager": {
        "model_name": 'transformers', # such as 'openai' or 'ollama' ...
        "configs": {
            "model": LLM_MODEL,
            "num_gpu": 1,
            "main_gpu": 0,
            "do_sample": False,
            "max_tokens": 384,
        }
    },
    "extract_threshold": 0.1,
    "index_strategy": "embedding",
    "text_embedder": {
        "model_name": "huggingface",
        "configs": {
            "model": EMBEDDING_MODEL_PATH,
            "embedding_dims": 384,
            "model_kwargs": {"device": "cpu"},
        },
    },
    "retrieve_strategy": "embedding",
    "embedding_retriever": {
        "model_name": "qdrant",
        "configs": {
            "collection_name": "my_long_term_chat",
            "embedding_model_dims": 384,
            "path": str(ROOT / "demo-data-practice" / "qdrant"),
            "on_disk": True,
        }
    },
    # "summary_retriever": {
    #     "model_name": "qdrant",
    #     "configs": {
    #         "collection_name": "my_chat_summaries",
    #         "embedding_model_dims": 384,
    #         "path": "./my_chat_summaries",
    #     }
    # },
    "update": "offline",
    "logging": {
        "level": "DEBUG",
        "file_enabled": True,
        "log_dir": RUN_LOG_DIR,
    }
}

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=("write", "recall"))
args = parser.parse_args()

lightmem = LightMemory.from_config(config_dict)
print("Qwen 运行设备:", lightmem.manager.client.device)
# lightmem.embedding_retriever.client.close()
print("LightMem 初始化成功")


messages = [
    {
        "role": "user",
        "content": "My pet dog is named Mochi.",
        "time_stamp": "2026-12-01",
    },
    {
        "role": "assistant",
        "content": "I'll remember your dog's name.",
        "time_stamp": "2026-12-01",
    },
]

try:
    if args.action == "write":
        result = lightmem.add_memory(
            messages=messages,
            force_segment=True,
            force_extract=True,
        )
        print("提取调用数:", result["api_call_nums"])
        for entry in lightmem.embedding_retriever.get_all(with_vectors=False):
            print("数据库中的记忆:", entry["payload"]["memory"])
    else:
        question = "What is the name of my dog?"
        memories = lightmem.retrieve(question, limit=3)
        print("检索到的记忆:")
        for memory in memories:
            print(memory)
finally:
    lightmem.embedding_retriever.client.close()