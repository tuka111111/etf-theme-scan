# 変数一覧

この文書は Step6 から Step10 で使う主要フィールド、設定キー、CLI 引数をまとめる。既存 schema や列は削除・変更しない。

## Step6 decision JSON

| Field | Type | 意味 | 備考 |
|---|---|---|---|
| `schema_version` | string | Step6 出力スキーマ | 現行は `1.1.0` |
| `generated_at_utc` | string | 生成時刻 UTC | ISO 形式 |
| `asof_date_utc` | string | 判断対象日 UTC | `YYYY-MM-DD` |
| `asof_local` | string | dashboard 由来のローカル時刻 | 欠損時は `unknown` |
| `asof_utc` | string | 正規化済み UTC 時刻 | 欠損時は現在時刻で補完 |
| `thresholds` | object | `config/scoring.yaml` の閾値 | `1D` / `5D` / `20D` |
| `rules` | object | `config/rules.yaml` のルール | flags / env_bias |
| `rules_source` | string | ルールソース | digest 用 |
| `rules_hash` | string | ルールハッシュ | Step10 の同期確認に使用 |
| `themes` | list[string] | dashboard 内の theme | ETF env 行から抽出 |
| `risk_mode.mode` | string | 市場環境 | `RISK_ON` / `NEUTRAL` / `RISK_OFF` |
| `risk_mode.strength` | number | ETF env score 平均 | 0-100 scale |
| `risk_mode.reasons` | list | risk mode 理由 | 現状は空配列 |
| `etf_daily_env` | list[object] | theme 別 ETF 環境 | `theme` / `env` / `score` / `flags` |
| `tradable_themes` | list[string] | 取引可能 theme | `RISK_OFF` では空 |
| `picks.ENTER` | list[object] | ENTER 候補 | Step10 の唯一ソース |
| `picks.WATCH` | list[object] | 監視候補 | ENTER へ昇格しない |
| `picks.AVOID` | list[object] | 回避候補 | ENTER へ昇格しない |
| `warnings` | object | flags 出現回数 | 上位 flags |
| `debug.input_path` | string | 入力 dashboard | relative 表示 |
| `debug.score_col` | string | 使用 score カラム | default `score_total` |
| `debug.min_score` | number | 事前フィルタ | default `80.0` |
| `debug.top_n` | number | 候補上限 | default `10` |

## Step6 pick row

| Field | Type | 意味 |
|---|---|---|
| `symbol` | string | 銘柄シンボル |
| `theme` | string | テーマ / ETF グループ |
| `score_total` | number | 0-100 scale の元スコア |
| `score_adjusted` | number | rules 適用後スコア |
| `env` | string | 銘柄または ETF の環境 bias |
| `trend` | string | トレンド方向 |
| `action` | string | `BUY` / `WATCH` / `AVOID` |
| `flags` | list[string] | 判定時の flags |
| `notes` | list[string] | `clean` / `below threshold` など |
| `threshold_used` | string | 例: `20D=80.0` |
| `rules_applied` | list[string] | 適用された rule の要約 |

## Step7 trade_actions CSV

| Column | 意味 |
|---|---|
| `schema_version` | `step7_trade_action_v1` |
| `asof_date_jst` | 行動日 JST |
| `action_ts_jst` | 行動時刻 JST |
| `created_at_jst` | レコード作成時刻 JST |
| `decision_id` | 対応する判断 ID |
| `theme` | テーマ |
| `symbol` | 銘柄 |
| `action` | `ENTER` / `WATCH` / `SKIP` / `EXIT` |
| `notes` | 255文字以内のメモ |
| `score_total` | Step6 / Step5 由来スコア |
| `env_bias` | 銘柄 env bias |
| `env_confidence` | 銘柄 env confidence |
| `etf_env_bias` | ETF env bias |
| `etf_env_confidence` | ETF env confidence |
| `flags` | flags 文字列 |
| `status` | `active` / `edited` / `obsolete` |
| `source` | 入力元 |
| `run_id` | 実行 ID |
| `snapshot_id` | 入力 snapshot ID |
| `updated_from_ts_jst` | 更新元行の時刻 |
| `debug_json` | 補足 debug 情報 |
| `threshold_used` | Step6 由来閾値 |
| `rules_applied` | Step6 由来ルール |
| `score_adjusted` | Step6 由来補正後スコア |

## Step8 score_validation CSV

| Column | 意味 |
|---|---|
| `horizon` | return 計測日数 |
| `group_type` | `score_bucket` / `env` / `flag` |
| `group_key` | bucket 名、env 値、flag 名 |
| `avg_return` | 平均 return |
| `win_rate` | return が正だった比率 |
| `sample` | サンプル数 |
| `median_return` | return 中央値 |
| `return_basis` | return の定義。`symbol_close_to_close` = 各 BUY pick 自身の asof_date 終値 → N 営業日後終値（追加列） |

`score_validation_picks.csv`（pick × horizon 明細）: `asof_date, symbol, theme, score_total, env, flags, horizon, entry_date, entry_close, exit_date, exit_close, return, return_basis`

## Step10 summary JSON

| Field | Type | 意味 |
|---|---|---|
| `schema_version` | string | `step10_summary_v1` |
| `generated_at_utc` | string | 生成時刻 UTC |
| `asof_date_utc` | string | Step6 由来の判断対象日 |
| `decision_path` | string | 読み取った decision path |
| `trades_dir` | string | 読み取った Step7 trades dir |
| `decision_status` | string | `ok` / `missing_or_invalid` |
| `risk_mode` | object | Step6 由来 risk mode |
| `tradable_themes` | list[string] | Step6 由来取引可能 theme |
| `counts.enter` | number | Step6 ENTER 件数 |
| `counts.watch` | number | Step6 WATCH 件数 |
| `counts.avoid` | number | Step6 AVOID 件数 |
| `enter_candidates` | list[object] | Step6 `picks.ENTER` の表示用抜粋 |
| `no_trade.is_no_trade` | boolean | NO TRADE 判定 |
| `no_trade.reason` | string | NO TRADE 理由 |
| `decision_digest.decision_hash` | string | asof date + ENTER symbols の hash |
| `decision_digest.decision_id` | string | decision ID |
| `decision_digest.enter_symbols` | list[string] | ENTER symbols |
| `agent.verdict` | string | `ENTER_OK` / `NO_TRADE` |
| `agent.reason` | string | checklist の結論理由 |
| `agent.checks` | list[object] | checklist 詳細 |
| `agent.failed_checks` | list[string] | 失敗した check ID |
| `debug_step10.rules_loaded` | boolean | rules 読み込み結果 |
| `debug_step10.rules_hash` | string | rules hash |
| `watchlist_path` | string | watchlist 出力 path |
| `message_preview` | string | 通知文プレビュー |
| `warnings` | list[string] | summary 作成時の警告 |

## Step10 deviation JSON

| Field | Type | 意味 |
|---|---|---|
| `schema_version` | string | `step10_deviation_v2` |
| `generated_at_utc` | string | 生成時刻 UTC |
| `asof_date_utc` | string | 判断対象日 |
| `window_days` | number | 逸脱集計窓 |
| `window_start_date` | string | 集計開始日 |
| `window_end_date` | string | 集計終了日 |
| `decision_enter_symbols` | list[string] | Step6 ENTER symbols |
| `trade_enter_symbols_today` | list[string] | Step7 当日 ENTER symbols |
| `deviations_today` | list[object] | 当日の逸脱詳細 |
| `deviation_events` | list[object] | スコア付き逸脱イベント |
| `deviation_count_today` | number | 当日逸脱イベント数 |
| `deviation_score_today` | number | 当日逸脱スコア |
| `deviation_count_7d` | number | window 内逸脱イベント数 |
| `deviation_score_7d` | number | window 内逸脱スコア |
| `level_7d` | string | `OK` / `WARN` / `CRITICAL` / `UNKNOWN` |
| `level_reason` | string | 7日評価理由 |
| `counts.deviation_today` | number | 当日逸脱詳細件数 |
| `counts.deviation_7d` | number | 逸脱発生日数 |
| `counts.unknown_symbol_days_7d` | number | 不明 symbol 逸脱日数 |
| `counts.no_trade_ignored_streak` | number | NO TRADE 無視の連続日数 |
| `warning_level` | string | 表示用警告レベル |
| `warning_reason` | string | 主な警告理由 |
| `warning_reasons` | list[string] | 警告理由一覧 |

## Step10 alerts JSONL

| Field | Type | 意味 |
|---|---|---|
| `ts_utc` | string | alert record 作成時刻 |
| `asof_date_utc` | string | 判断対象日 |
| `event_id` | string | 冪等キー |
| `dedup_key` | string/null | 種別単位の重複抑止キー |
| `kind` | string | `RUN_SUMMARY` / `ENTER_ALERT` / `NO_TRADE_NOTICE` / `DEVIATION_*` / `AGENT_EXT_COMMENT` |
| `payload` | object | 通知・表示用 payload |
| `result` | string | `sent` / `logged_only` / `failed` / `skipped_duplicate` |

## Config keys

| File | Key | 意味 |
|---|---|---|
| `config/scoring.yaml` | `thresholds.1D` | 1日 horizon 閾値 |
| `config/scoring.yaml` | `thresholds.5D` | 5日 horizon 閾値 |
| `config/scoring.yaml` | `thresholds.20D` | 20日 horizon 閾値 |
| `config/rules.yaml` | `flags.ignore` | WATCH 化または除外理由になる flags |
| `config/rules.yaml` | `flags.weight` | スコア補正倍率 |
| `config/rules.yaml` | `env_bias.<env>.action` | `allow` / `skip` |
| `config/rules.yaml` | `env_bias.<env>.score_adjust` | スコア加減算 |
| `config/rules.yaml` | `agent.require_enter_min_count` | agent checklist の最低 ENTER 件数 |
| `config/rules.yaml` | `agent.risk_mode_policy.allow` | agent が許可する risk mode |
| `config/rules.yaml` | `agent.flag_weight_policy.*` | agent 側の実効スコア確認 |
| `config/rules.yaml` | `agent.env_policy.*` | agent 側の ETF env 確認 |
| `config/step10_alerts.yaml` | `enabled` | 通知許可 |
| `config/step10_alerts.yaml` | `max_items` | 通知に含める最大 ENTER 件数 |
| `config/step10_alerts.yaml` | `webhook_env` | webhook URL を読む環境変数名 |

## CLI arguments

| Command | Argument | 意味 |
|---|---|---|
| `step6_decision.py` | `--out` | 出力 root |
| `step6_decision.py` | `--dashboard` | Step5 dashboard path |
| `step6_decision.py` | `--config-dir` | scoring / rules の directory |
| `step6_decision.py` | `--horizon` | 使用閾値 key |
| `step6_decision.py` | `--min-score` | 候補抽出の最低スコア |
| `step6_decision.py` | `--top-n` | 候補件数上限 |
| `step6_decision.py` | `--score-col` | score 入力列 |
| `step7_trade_append.py` | `--out` | 出力 root |
| `step7_trade_append.py` | `--theme` | テーマ |
| `step7_trade_append.py` | `--symbol` | 銘柄 |
| `step7_trade_append.py` | `--action` | `ENTER` / `WATCH` / `SKIP` / `EXIT` |
| `step7_trade_append.py` | `--notes` | メモ |
| `step8_validation_score.py` | `--decision_csv` | 検証対象 decision CSV |
| `step8_validation_score.py` | `--prices_dir` | theme 価格 CSV directory |
| `step8_validation_score.py` | `--out_dir` | 検証出力 directory |
| `step8_validation_score.py` | `--horizons` | comma-separated horizons |
| `step10_daily_runner.py` | `--out` | 出力 root |
| `step10_daily_runner.py` | `--window-days` | 逸脱集計窓 |
| `step10_daily_runner.py` | `--send` | 通知送信を許可 |
| `step10_daily_runner.py` | `--agent-ext` | 外部 AI コメント生成 |
| `step10_dashboard.py` | `--out` | 表示対象 out root |
| `step10_dashboard.py` | `--date` | 表示対象日 |
