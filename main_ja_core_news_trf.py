from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List, Optional
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine, OperatorConfig
from presidio_anonymizer.operators import Operator, OperatorType
from presidio_analyzer.nlp_engine import NlpEngineProvider
import uvicorn

app = FastAPI()

# NLPエンジンセットアップ
configuration = {
    "nlp_engine_name": "spacy",
    "models": [
        {"lang_code": "ja", "model_name": "ja_core_news_trf"}
    ],
}
provider = NlpEngineProvider(nlp_configuration=configuration)
nlp_engine = provider.create_engine()

analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["ja"])
anonymizer = AnonymizerEngine()

# 匿名化のためのマッピング辞書
entity_mapping = {}

class InstanceCounterAnonymizer(Operator):
    """
    エンティティ値をユニークな識別子に置き換える匿名化オペレータ
    """
    
    REPLACING_FORMAT = "<{entity_type}_{index}>"
    
    def operate(self, text: str, params: Dict = None) -> str:
        """テキストを匿名化する"""
        
        entity_type: str = params["entity_type"]
        
        # entity_mappingはエンティティタイプごとのマッピングを含む辞書
        entity_mapping: Dict[str, Dict[str, str]] = params["entity_mapping"]
        
        entity_mapping_for_type = entity_mapping.get(entity_type, {})
        if not entity_type in entity_mapping:
            entity_mapping[entity_type] = {}
            entity_mapping_for_type = entity_mapping[entity_type]
        
        # 元のテキストがエンティティマッピングの値に含まれるか確認
        for token, original in entity_mapping_for_type.items():
            if original == text:
                return token
            
        previous_index = self._get_last_index(entity_mapping_for_type)
        new_text = self.REPLACING_FORMAT.format(
            entity_type=entity_type, index=previous_index + 1
        )
        
        # キーを匿名化トークン、値を元のテキストにする
        entity_mapping[entity_type][new_text] = text
        return new_text
        
    @staticmethod
    def _get_last_index(entity_mapping_for_type: Dict) -> int:
        """指定されたエンティティタイプの最後のインデックスを取得"""
        return len(entity_mapping_for_type)
        
    def validate(self, params: Dict = None) -> None:
        """オペレータのパラメータを検証"""
        
        if "entity_mapping" not in params:
            raise ValueError("entity_mappingパラメータが必要です")
        if "entity_type" not in params:
            raise ValueError("entity_typeパラメータが必要です")
            
    def operator_name(self) -> str:
        return "entity_counter"
        
    def operator_type(self) -> OperatorType:
        return OperatorType.Anonymize

# カスタムAnonymizerをエンジンに追加
anonymizer_engine = AnonymizerEngine()
anonymizer_engine.add_anonymizer(InstanceCounterAnonymizer)

class TextRequest(BaseModel):
    text: str
    
@app.post("/anonymize_text")
def anonymize_text(req: TextRequest):
    """テキストを匿名化し、後で復元できるようにマッピングを保持する"""
    print(req)
    results = analyzer.analyze(
        text=req.text,
        entities=["PERSON", "PHONE_NUMBER"],
        language="ja"
    )

    # 匿名化
    anonymized_result = anonymizer_engine.anonymize(
        text=req.text,
        analyzer_results=results,
        operators={
            "DEFAULT": OperatorConfig(
                "entity_counter",
                params={"entity_mapping": entity_mapping}
            )
        }
    )
    
    return { "text": anonymized_result.text }

@app.post("/deanonymize_text")
def deanonymize_text_content(req: TextRequest):
    """
    匿名化されたテキスト内のトークンを復元する
    """
    print(req)
    
    # マッピングが空の場合、エラーを返す
    if not entity_mapping:
        return {"error": "マッピングが存在しません。先に/anonymizeエンドポイントを呼び出してください。"}

    try:
        anonymized_text = req.text
        # トークンを検索して置換
        for _, mapping in entity_mapping.items():
            for token, original in mapping.items():
                anonymized_text = anonymized_text.replace(token, original)

        return {"original_text": anonymized_text}
    except Exception as e:
        return {"error": f"予期しないエラーが発生しました: {str(e)}"}

if __name__ == "__main__":
    uvicorn.run("main_ja_core_news_trf:app", host="0.0.0.0", port=8000, reload=True)
