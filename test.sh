#!/bin/bash

source venv/bin/activate

echo "======================"
echo "基本ケース"
echo "======================"

Input="山口の電話番号は090-000-0002です"
echo "=== 設問01 ==="
echo "$Input"
python3 test.py "$Input"

Input="ジョンの電話番号は090-000-0001で、山口の電話番号は090-000-0002です"
echo "=== 設問02 ==="
echo "$Input"
python3 test.py "$Input"

Input="株式会社ABCの電話番号は090-000-0003です"
echo "=== 設問03 ==="
echo "$Input"
python3 test.py "$Input"


echo ""
echo "======================"
echo "曖昧固有名詞（山口問題）"
echo "======================"

Input="山口さんの電話番号は090-1111-2222です"
echo "=== 設問04 ==="
echo "$Input"
python3 test.py "$Input"

Input="山口県山口市の山口の電話番号は090-1111-2222です"
echo "=== 設問05 ==="
echo "$Input"
python3 test.py "$Input"

Input="山口に住む山口さんの電話番号は090-1111-2222です"
echo "=== 設問06 ==="
echo "$Input"
python3 test.py "$Input"


echo ""
echo "======================"
echo "PHONE番号境界・崩壊ケース"
echo "======================"

Input="山口090-1111-2222"
echo "=== 設問07 ==="
echo "$Input"
python3 test.py "$Input"

Input="山口さんの番号09011112222は会社用です"
echo "=== 設問08 ==="
echo "$Input"
python3 test.py "$Input"

Input="090-1111-2222は山口の番号です"
echo "=== 設問09 ==="
echo "$Input"
python3 test.py "$Input"


echo ""
echo "======================"
echo "複数人物・一貫性テスト"
echo "======================"

Input="ジョンと山口と田中の電話番号は080-1111-1111、090-2222-2222、070-3333-3333です"
echo "=== 設問10 ==="
echo "$Input"
python3 test.py "$Input"

Input="山口と山口と山口の電話番号は090-1111-1111です"
echo "=== 設問11 ==="
echo "$Input"
python3 test.py "$Input"


echo ""
echo "======================"
echo "混在・構造破壊テスト"
echo "======================"

Input="株式会社山口の山口さんの電話番号は090-1111-2222です"
echo "=== 設問12 ==="
echo "$Input"
python3 test.py "$Input"

Input="東京大学山口研究室の電話番号は03-1111-2222です"
echo "=== 設問13 ==="
echo "$Input"
python3 test.py "$Input"

Input="山口県山口市山口の090-1111-2222です"
echo "=== 設問14 ==="
echo "$Input"
python3 test.py "$Input"
