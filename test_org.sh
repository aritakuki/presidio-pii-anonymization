#!/bin/bash

source venv/bin/activate

Input="山口の電話番号は090-6136-9320です"
echo "=== 設問01 ==="
echo "$Input"
python3 test.py "$Input"

Input="ジョンの電話番号は090-000-0001で、山口の電話番号は090-6136-9320です"
echo "=== 設問02 ==="
echo "$Input"
python3 test.py "$Input"

Input="株式会社ABCの電話番号は090-6136-9320です"
echo "=== 設問03 ==="
echo "$Input"
python3 test.py "$Input"
