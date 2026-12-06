# スナイパー式ダッシュボード（MVP）

## セットアップ手順

### 1. 仮想環境作成
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. 依存インストール
```bash
pip install -r requirements.txt
```

### 3. 起動コマンド
```bash
streamlit run main.py
```
`app/` ディレクトリ内で実行してください。

## データ配置場所
- `data/universe.csv`
- `data/positions.csv`

CSVが未存在の場合は初回起動時に自動生成されます。

## ページ構成
- `COMMAND`: 即断用の市場状態・上位候補・トリガー確認
- `SCREENER`: セクターやセットアップで候補精査
- `CHART`: ティッカーのタイミング確認
- `POSITION`: 保有ポジションの出口管理
