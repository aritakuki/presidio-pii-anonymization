from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List
import re
import uvicorn
from presidio_analyzer import (
    AnalyzerEngine,
    EntityRecognizer,
    RecognizerResult,
    Pattern,
    PatternRecognizer
)
from presidio_analyzer.predefined_recognizers import PhoneRecognizer
from presidio_analyzer.nlp_engine import (
    NlpEngineProvider
)
from presidio_anonymizer import (
    AnonymizerEngine,
    OperatorConfig
)
from presidio_anonymizer.operators import (
    Operator,
    OperatorType
)
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# ==================================================
# 日本語NER - transformers + 公開日本語NERモデル
# ==================================================
DEVICE = 0 if torch.cuda.is_available() else -1

# 公開されている日本語NERモデルを使用
MODEL_NAME = "megagonlabs/bert-base-japanese-v2"
NER_MODEL_NAME = "bert-base-multilingual-uncased"

try:
    tokenizer = AutoTokenizer.from_pretrained(
        "cl-tohoku/bert-base-japanese-v2",
        trust_remote_code=True
    )
    model = AutoModelForTokenClassification.from_pretrained(
        "bert-base-multilingual-cased",
        trust_remote_code=True
    )
except Exception as e:
    print(f"Warning: Model loading error: {e}")
    print("Falling back to simpler approach...")
    tokenizer = None
    model = None

if tokenizer is not None and model is not None:
    ner_pipeline = pipeline(
        "token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=DEVICE
    )
else:
    ner_pipeline = None

PHONE_PATTERN = re.compile(
    r"0\d{1,4}-\d{1,4}-\d{3,4}"
)

class JapaneseBERTNERRecognizer(EntityRecognizer):
    """日本語固有名詞抽出Recognizer"""
    
    def __init__(self, pipeline_model=None):
        super().__init__(
            supported_entities=[
                "PERSON",
                "ORGANIZATION",
                "LOCATION"
            ]
        )
        self.pipeline = pipeline_model

    def analyze(
        self, text: str, entities: List[str], nlp_artifacts=None
    ):
        """
        BERTパイプラインで固有名詞を抽出
        """
        if self.pipeline is None:
            return []

        try:
            predictions = self.pipeline(text)
        except Exception as e:
            print(f"NER Error: {e}")
            return []

        # ラベルマッピング
        label_map = {
            "PER": "PERSON",
            "ORG": "ORGANIZATION",
            "LOC": "LOCATION",
            "PERSON": "PERSON",
            "ORGANIZATION": "ORGANIZATION",
            "LOCATION": "LOCATION"
        }

        out = []
        seen_spans = set()

        for pred in predictions:
            entity_label = pred.get("entity_group", "").upper()
            
            # BIOタグの prefix を取る
            if entity_label.startswith("B-"):
                entity_label = entity_label[2:].upper()
            elif entity_label.startswith("I-"):
                entity_label = entity_label[2:].upper()

            # サポートされているラベルか確認
            if entity_label not in label_map:
                continue

            entity_type = label_map[entity_label]
            
            # リクエストで要求されているエンティティか確認
            if entity_type not in entities:
                continue

            entity_text = pred.get("word", "").strip()
            if not entity_text:
                continue

            start = pred.get("start", 0)
            end = pred.get("end", 0)
            score = float(pred.get("score", 0.9))

            # 重複排除
            span = (start, end)
            if span in seen_spans:
                continue
            seen_spans.add(span)

            print(
                f"BERT-NER [{entity_type}] '{entity_text}' "
                f"(score: {score:.2f}, pos: {start}-{end})"
            )

            # 電話番号誤認識除外（ORGANIZATIONのみ）
            if entity_type == "ORGANIZATION":
                if PHONE_PATTERN.search(entity_text):
                    print("SKIP ORG(phone)")
                    continue

            out.append(
                RecognizerResult(
                    entity_type=entity_type,
                    start=start,
                    end=end,
                    score=score
                )
            )

        return out

# ==================================================
# spaCy NLP Engine
# ==================================================
configuration = {
    "nlp_engine_name": "spacy",
    "models": [
        {
            "lang_code": "ja",
            "model_name": "ja_core_news_trf"
        }
    ],
}
provider = NlpEngineProvider(nlp_configuration=configuration)
nlp_engine = provider.create_engine()

# ==================================================
# Analyzer
# ==================================================
analyzer = AnalyzerEngine(
    nlp_engine=nlp_engine,
    supported_languages=["ja"]
)

# 日本語PII抽出モデル（LFM2-350M-PII-Extract-JP）を統合
class JapanesePIIRecognizer(EntityRecognizer):
    def __init__(self):
        super().__init__(supported_entities=["EMAIL_ADDRESS"])
        self.model_name = "LiquidAI/LFM2-350M-PII-Extract-JP"
        self.model_loaded = False  # LFM2モデルはロードしない（正規表現のみ使用）
    
    def analyze(self, text, entities, nlp_artifacts=None):
        results = []
        
        # 正規表現でメールアドレスを検出
        import re
        email_pattern = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
        
        for match in email_pattern.finditer(text):
            start, end = match.span()
            results.append(
                RecognizerResult(
                    entity_type="EMAIL_ADDRESS",
                    start=start,
                    end=end,
                    score=0.95  # BERT NERより高いスコアで優先
                )
            )
        
        return results

# 日本語PIIリコグナイザーを追加
pii_recognizer = JapanesePIIRecognizer()
analyzer.registry.add_recognizer(pii_recognizer)

# 日本の電話番号形式に対応したPhoneRecognizerを追加
phone_recognizer = PhoneRecognizer(
    supported_regions=["JP"],
    supported_language="ja",
    context=["電話", "番号"]
)
analyzer.registry.add_recognizer(phone_recognizer)

analyzer.registry.add_recognizer(
    JapaneseBERTNERRecognizer(ner_pipeline)
)

# ==================================================
# Custom anonymizer
# ==================================================
entity_mapping: Dict[str, Dict[str, str]] = {}

class InstanceCounterAnonymizer(Operator):
    REPLACING_FORMAT = "<{entity_type}_{index}>"

    def operate(self, text, params=None):
        entity_type = params["entity_type"]
        mapping = params["entity_mapping"]

        if entity_type not in mapping:
            mapping[entity_type] = {}

        entity_map = mapping[entity_type]

        # 同一文字列なら同一token
        for token, original in entity_map.items():
            if original == text:
                return token

        index = len(entity_map)
        token = (
            self.REPLACING_FORMAT
            .format(entity_type=entity_type, index=index)
        )
        entity_map[token] = text
        return token

    def validate(self, params=None):
        pass

    def operator_name(self):
        return "entity_counter"

    def operator_type(self):
        return OperatorType.Anonymize

anonymizer = AnonymizerEngine()
anonymizer.add_anonymizer(InstanceCounterAnonymizer)

# ==================================================
# FastAPI
# ==================================================
app = FastAPI()

class TextRequest(BaseModel):
    text: str

@app.post("/anonymize_text")
def anonymize_text(req: TextRequest):
    results = analyzer.analyze(
        text=req.text,
        entities=[
            "PERSON",
            "ORGANIZATION",
            "LOCATION",
            "PHONE_NUMBER",
            "EMAIL_ADDRESS"
        ],
        language="ja"
    )

    # デバッグ: 全ての検出結果を表示
    print("\n=== ALL DETECTIONS ===")
    for r in results:
        print(f"{r.entity_type} (score: {r.score:.2f}): {req.text[r.start:r.end]}")

    # PHONE_NUMBER優先フィルタリング
    phone_spans = [
        (r.start, r.end)
        for r in results
        if r.entity_type == "PHONE_NUMBER"
    ]

    # EMAIL_ADDRESS優先フィルタリング
    email_spans = [
        (r.start, r.end)
        for r in results
        if r.entity_type == "EMAIL_ADDRESS"
    ]

    filtered = []
    for r in results:
        if r.entity_type in ["ORGANIZATION", "LOCATION"]:
            phone_overlap = any(
                not (r.end <= ps or r.start >= pe)
                for ps, pe in phone_spans
            )
            email_overlap = any(
                not (r.end <= es or r.start >= ee)
                for es, ee in email_spans
            )
            if phone_overlap or email_overlap:
                continue
        filtered.append(r)

    results = filtered

    anonymized = anonymizer.anonymize(
        text=req.text,
        analyzer_results=results,
        operators={
            "DEFAULT": OperatorConfig(
                "entity_counter",
                params={
                    "entity_mapping": entity_mapping
                }
            )
        }
    )

    return {"text": anonymized.text}

@app.post("/deanonymize_text")
def deanonymize_text(req: TextRequest):
    text = req.text
    for _, mapping in entity_mapping.items():
        for token, original in mapping.items():
            text = text.replace(token, original)
    return {"text": text}

# ==================================================
# Run
# ==================================================
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )
