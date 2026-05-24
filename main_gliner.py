from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List
import re
import uvicorn

from presidio_analyzer import (
    AnalyzerEngine,
    EntityRecognizer,
    RecognizerResult
)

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

from gliner import GLiNER


# ==================================================
# GLiNER
# ==================================================

gliner_model = GLiNER.from_pretrained(
    "urchade/gliner_base"
)

PHONE_PATTERN = re.compile(
    r"0\d{1,4}-\d{1,4}-\d{3,4}"
)


class GLiNERRecognizer(EntityRecognizer):

    def __init__(self, model):

        super().__init__(
            supported_entities=[
                "PERSON",
                "ORGANIZATION"
            ]
        )

        self.model = model

    def analyze(
        self,
        text: str,
        entities: List[str],
        nlp_artifacts=None
    ):

        label_map = {
            "PERSON": "person",
            "ORGANIZATION": "organization"
        }

        labels = [
            label_map[e]
            for e in entities
            if e in label_map
        ]

        if not labels:
            return []

        predictions = self.model.predict_entities(
            text,
            labels
        )

        out = []

        for r in predictions:

            label = r["label"].upper()

            entity_text = text[
                r["start"]:r["end"]
            ]

            print(
                f"GLiNER [{label}] '{entity_text}'"
            )

            # 電話番号誤認識除外
            if label == "ORGANIZATION":

                if PHONE_PATTERN.search(
                    entity_text
                ):

                    print(
                        "SKIP ORG(phone)"
                    )

                    continue

            out.append(
                RecognizerResult(
                    entity_type=label,
                    start=r["start"],
                    end=r["end"],
                    score=float(
                        r.get(
                            "score",
                            0.85
                        )
                    )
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

provider = NlpEngineProvider(
    nlp_configuration=configuration
)

nlp_engine = provider.create_engine()


# ==================================================
# Analyzer
# ==================================================

analyzer = AnalyzerEngine(
    nlp_engine=nlp_engine,
    supported_languages=["ja"]
)

analyzer.registry.add_recognizer(
    GLiNERRecognizer(
        gliner_model
    )
)


# ==================================================
# Custom anonymizer
# ==================================================

entity_mapping: Dict[
    str,
    Dict[str, str]
] = {}


class InstanceCounterAnonymizer(
    Operator
):

    REPLACING_FORMAT = (
        "<{entity_type}_{index}>"
    )

    def operate(
        self,
        text,
        params=None
    ):

        entity_type = params[
            "entity_type"
        ]

        mapping = params[
            "entity_mapping"
        ]

        if entity_type not in mapping:

            mapping[
                entity_type
            ] = {}

        entity_map = mapping[
            entity_type
        ]

        # 同一文字列なら同一token
        for token, original in (
            entity_map.items()
        ):

            if original == text:

                return token

        index = len(entity_map)

        token = (
            self.REPLACING_FORMAT
            .format(
                entity_type=entity_type,
                index=index
            )
        )

        entity_map[
            token
        ] = text

        return token

    def validate(
        self,
        params=None
    ):
        pass

    def operator_name(
        self
    ):
        return "entity_counter"

    def operator_type(
        self
    ):
        return (
            OperatorType.Anonymize
        )


anonymizer = AnonymizerEngine()

anonymizer.add_anonymizer(
    InstanceCounterAnonymizer
)


# ==================================================
# FastAPI
# ==================================================

app = FastAPI()


class TextRequest(
    BaseModel
):
    text: str


@app.post(
    "/anonymize_text"
)
def anonymize_text(
    req: TextRequest
):

    results = analyzer.analyze(
        text=req.text,
        entities=[
            "PERSON",
            "ORGANIZATION",
            "PHONE_NUMBER"
        ],
        language="ja"
    )

    # --------------------------
    # PHONE_NUMBER優先
    # --------------------------

    phone_spans = [

        (r.start, r.end)

        for r in results

        if (
            r.entity_type
            == "PHONE_NUMBER"
        )
    ]

    filtered = []

    for r in results:

        if (
            r.entity_type
            == "ORGANIZATION"
        ):

            overlap = any(

                not (
                    r.end <= ps
                    or r.start >= pe
                )

                for ps, pe
                in phone_spans
            )

            if overlap:

                print(
                    "DROP ORG overlap:",
                    req.text[
                        r.start:r.end
                    ]
                )

                continue

        filtered.append(r)

    results = filtered

    print(
        "\nFINAL RESULTS"
    )

    for r in results:

        print(
            r.entity_type,
            req.text[
                r.start:r.end
            ]
        )

    anonymized = anonymizer.anonymize(
        text=req.text,
        analyzer_results=results,
        operators={

            "DEFAULT":

            OperatorConfig(
                "entity_counter",
                params={
                    "entity_mapping":
                    entity_mapping
                }
            )
        }
    )

    return {
        "text":
        anonymized.text
    }


@app.post(
    "/deanonymize_text"
)
def deanonymize_text(
    req: TextRequest
):

    text = req.text

    for _, mapping in (
        entity_mapping.items()
    ):

        for token, original in (
            mapping.items()
        ):

            text = text.replace(
                token,
                original
            )

    return {
        "text": text
    }


# ==================================================
# Run
# ==================================================

if __name__ == "__main__":

    uvicorn.run(
        "main_gliner:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )
