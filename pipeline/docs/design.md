# 設計書

## 目的

このプロジェクトは ETF / Theme ベースのスコアリングと意思決定を日次運用に落とし込むためのパイプラインである。目的は、毎日同じ判断フローへ入り、ENTER 候補または NO TRADE を迷わず確認できる状態を作ること。

## 設計原則

- 判断ロジックの唯一の源泉は Step6。
- Step7 以降は判断を変更しない。
- 出力は append-only を基本とし、`*_latest` だけは最新参照用に上書きする。
- 既存 CSV / JSON の列順、意味、`schema_version` は削除・変更しない。
- 失敗時は silent fail せず、例外、ログ、または出力フィールドに reason を残す。
- コードや文書に private なローカルパスやユーザー名を含めない。

## コンポーネント責務

| Step | Entry point | 責務 | 判断変更 |
|---|---|---|---|
| Step6 | `pipeline/step6_decision.py` | dashboard と設定から BUY / WATCH / AVOID を確定する | 可 |
| Step7 | `pipeline/step7_trade_append.py` | 実行・見送り・出口などの行動を追記する | 不可 |
| Step8 | `pipeline/step8_validation_score.py` | 過去判断と価格からスコア有効性を検証する | 不可 |
| Step9 | `pipeline/step9_config_wizard.py` など | 人間が設定を調整する | 設定変更のみ |
| Step10 | `pipeline/step10_daily_runner.py` | 日次サマリ、逸脱、通知ログ、watchlist を生成する | 不可 |
| Dashboard | `pipeline/step10_dashboard.py` | Step10 出力を読むだけで表示する | 不可 |

## 時間足

- 個別銘柄のスコア（`step3_env` / `step3_trend` / `step3_regime` / `step4_score`）は 1H 足（`HTF=1H`）で計算する。テーマ ETF の地合い（Step2 env / `step3_etf_env` → `risk_mode`・`tradable_themes`）は日足（`STEP2_TF=1D`）で判定する。これは意図した設計であり、`HTF` を 1D に変えて揃えない。
- 閾値の `1D` / `5D` / `20D` は検証 horizon（期間）であり、足の種類ではない。

## 実行スケジュール

launchd（ユーザーの LaunchAgents）で定期実行する。

| ジョブ | 実行スクリプト | 時刻（JST） |
|---|---|---|
| `com.you.stock.step6_7_10.daily` | `script/job_step6_7_10_daily.sh` → `run_pipeline.sh`（Step1〜Step10） | 火〜土 13:05 |
| `com.you.stock.step8.weekly` | `script/job_step8_weekly.sh` | 日 11:00 |

- 日次ジョブは、Yahoo の日足が確定したあとに実行する。米国株 23/5 取引の締め（20:00 ET）は米国標準時なら 10:00 JST、夏時間なら 09:00 JST だが、Yahoo の日足は締めのあともしばらく確定しない（出来高だけが入り、OHLC が空になる）。
- 2026-12-10 に 10:00〜15:00 JST の間 10 分おきに計測すると、33 銘柄（XME・SMH・XBI と各テーマの構成銘柄 10 銘柄ずつ）の米国 12/09 分の日足は、11:20〜11:30 JST の間に一斉に確定した。1H 足は 10:00 の時点ですでにそろっていた。前日は SMH が 10:26 までに確定し、XME・XBI は 10:41 でも確定していなかったので、確定時刻は日によってばらつく。
- 10:05 に実行していた 2026-12-09 と 2026-12-10 は、どちらも日足が確定せずに止まった。このため 13:05 に移し、計測した確定時刻から約 95 分の余裕を取っている。夏時間は締めが 1 時間早いので、余裕はさらに大きくなる。
- 確定前の日足は、Step2 が `status=missing`・`error_reason=incomplete_bar` として記録し、最新日の足だけを5分おきに最大3回取り直す。それでも ETF の最新の日足が使えない場合、`step3_etf_env` は理由をログに残して終了コード 1 で止まる。このため、その日は判断も通知も作られない。
- 日次ジョブが 0 以外で終わると、`script/job_step6_7_10_daily.sh` の終了 trap が `pipeline/step10_failure_notice.py` を呼ぶ。今回の実行分の stderr ログから止まったステップと最後のエラー行を取り出し、`RUN_FAILED` として `out/step10_daily/alerts.jsonl` に追記し、Step10 と同じ条件（`--send` と `config/step10_alerts.yaml` の `enabled`）で Discord に送る。event_id は日付・種別・ステップと理由のハッシュで作るため、同じ日に同じ理由で再び止まっても重複して送らない。パスは名前だけ、URL は `<url>` に置き換える。
- launchd の時刻指定はローカル時刻（JST）であり、米国の夏時間を考慮しない。そのため締め時刻や確定時刻を判定する処理は持たず、通年で同じ 13:05 に固定している。
- 2026-12-16 の実行では、米国 12/15 分の日足が終値だけ空のまま確定しなかった（始値・高値・安値は入っている）。これは Yahoo 側の欠落で、SPY・AAPL・^GSPC を含む米国銘柄すべてで同じ状態だった。20:16 JST の時点でも空のままだったため、実行を遅らせても解消しない。
- そのため Step2 は、取り直しのあとも日足の最新足が使えない銘柄について、Yahoo の chart の `regularMarketPrice` を終値として補う。補うのは、その足に始値・高値・安値があって終値だけが空であり、`regularMarketTime` が同じ日の 16:00 ET 以降で、価格が高値と安値の間にあるときだけである。補った行は `status=ok`・`error_reason=close_from_quote` とし、ログに警告を残す。出来高だけが入って OHLC が空の足（締め直後の未確定）は補わず、これまでどおり待つ。12/16 の計測では、全 222 銘柄で `regularMarketTime` が 12/15 16:00 ET を指し、価格は高値と安値の間にあった。また、前日分の `chartPreviousClose` は 220 銘柄で日足の終値と一致した（残る 2 銘柄は配当調整による差とみられる）。
- 日足が確定しないときに 1H 足から日足を組み立てる案は採らなかった。計測では、1H 足から組み立てた終値と正式な日足の終値の差が中央値 0.044%、最大 0.41% あり、保存する日足の作り方が変わるためである。
- 火〜土の実行は、それぞれ米国の月〜金の取引日に対応する。
- 価格は `prepost=False` で取得するため、1H 足・日足ともに通常取引時間（09:30〜16:00 ET）のデータだけを使う。実行時刻を締めのあとにしても、夜間セッションの値動きは集計に含まれない。
- Step8 は、土曜の日次ジョブのあとに実行する。launchd の `Weekday` は 0 と 7 が日曜、6 が土曜を表す。
- 米国の休場日も判定せずに実行する。

## 入出力契約

関連図:

- [シーケンス図](sequence.md)
- [状態遷移図](state-transition.md)

### Step6 Decision

Input:

- `out/step5_dashboard/dashboard.csv`
- `config/scoring.yaml`
- `config/rules.yaml`

Output:

- `out/step6_decision/decision_YYYY-MM-DD.json`
- `out/step6_decision/decision_YYYY-MM-DD.csv`
- `out/step6_decision/decision_latest.json`
- `out/step6_decision/decision_latest.csv`
- `out/step6_decision/history/decision_YYYY-MM-DD.json`
- `out/step6_decision/rollup_14d.json`

主な処理:

- ETF 行から `risk_mode` を決める。
- `RISK_OFF` の場合は `tradable_themes` を空にする。
- `tradable_themes` に含まれる銘柄だけを候補にする。
- `score_total`、`thresholds`、`rules`、`flags`、`env_bias` から `score_adjusted` と bucket を決める。
- BUY は出力 bucket では `ENTER` として扱う。

### Step7 Trade Append

Input:

- CLI 引数の `theme` / `symbol` / `action` / `notes`
- 任意で `out/step5_dashboard/dashboard.csv`
- 内部関数では `out/step6_decision/decision_latest.json` を参照可能

Output:

- `out/step7_trades/trade_actions_YYYY-MM-DD.csv`

主な処理:

- `ENTER` / `WATCH` / `SKIP` / `EXIT` の行動を追記する。
- 同一 symbol/date/decision_id/action/notes の重複はエラーにする。
- 既存 active 行がある場合は obsolete 行を追加し、新しい active 行を追記する。
- 既存カラムは維持し、追加情報は末尾カラムとして扱う。

### Step8 Score Validation

Note:

- AGENTS の primary entry point では `pipeline/step8_validate_score.py` とされているが、現行リポジトリに存在する実装は `pipeline/step8_validation_score.py`。
- 実行時は現行ファイル名を使う。将来 canonical 名の wrapper を追加する場合も、下記の入出力契約は維持する。

Input:

- `--decision_csv`
- `--prices_dir`

Output:

- `out/step8_validation/score_validation.csv`
- `out/step8_validation/validation_meta.json`
- `out/step8_validation/score_threshold_rationale.md`

主な処理:

- BUY 判断だけを検証対象にする。
- horizon ごとの将来 return を計算する。
- `score_bucket`、`env`、`flag` 単位で `avg_return` / `win_rate` / `sample` / `median_return` を集計する。
- 集計結果は当日判断に反映しない。

### Step10 Daily Runner

Input:

- `out/step6_decision/decision_latest.json`
- `out/step7_trades/trade_actions_*.csv`
- `config/rules.yaml`
- `config/step10_alerts.yaml`

Output:

- `out/step10_daily/summary_YYYY-MM-DD.json`
- `out/step10_daily/summary_latest.json`
- `out/step10_daily/deviation_YYYY-MM-DD.json`
- `out/step10_daily/deviation_latest.json`
- `out/step10_daily/watchlist_enter_YYYY-MM-DD.txt`
- `out/step10_daily/watchlist_enter_latest.txt`
- `out/step10_daily/alerts.jsonl`

主な処理:

- `picks.ENTER` を ENTER 候補の唯一ソースとして読む。
- `summary` に ENTER 件数、NO TRADE 理由、agent checklist をまとめる。
- Step7 の ENTER 行と Step6 の ENTER 候補を突合し、逸脱を検出する。
- `alerts.jsonl` は event_id / dedup_key で二重送信を防ぐ。
- 通知送信は `--send` と `config/step10_alerts.yaml` の両方で許可された場合だけ行う。

### Step10 Dashboard

Input:

- `out/step10_daily/summary_latest.json`
- `out/step10_daily/deviation_latest.json`
- `out/step10_daily/alerts.jsonl`

Output:

- なし

主な処理:

- Streamlit で Step10 出力を表示する。
- JSON 欠損や破損でも画面全体を落とさない。
- `NO TRADE` と `ENTER候補` を最上位に表示する。
- latest を表示しているとき、判定の asof が期待される最新の米国取引日より古ければ警告する。期待日は、JST 14:00（13:05 の日次実行と取り直しの時間を見込んだ時刻）を過ぎていれば前日、まだなら前々日から、直前の平日を取って決める（`pipeline/step10_freshness.py`）。米国の休場日は判定しないため、休場日の翌日は 1 営業日遅れと表示される。
- 表示中の summary より後に `RUN_FAILED` が記録されていれば、止まったステップと理由を警告する。どちらも表示だけで、判定は変えない。

## 実行例

```bash
python -m pipeline.step6_decision --out out --dashboard out/step5_dashboard/dashboard.csv --config-dir config --horizon 20D
python -m pipeline.step7_trade_append --out out --theme SMH --symbol NVDA --action ENTER --notes "manual"
python pipeline/step8_validation_score.py --decision_csv out/step6_decision/decision_latest.csv --prices_dir out/prices --out_dir out/step8_validation
python pipeline/step10_daily_runner.py --out out --window-days 7
streamlit run pipeline/step10_dashboard.py -- --out out
```

## 安全性

- `decision_latest.json` の意味は Step7 以降で変更しない。
- `trade_actions_*.csv` の既存列順は変更しない。
- `alerts.jsonl` は append-only。再実行時は同じ event_id を追記しない。
- private path は `_relative_path`、`_safe_path`、`_short_path` などで画面・通知上の露出を抑制する。
