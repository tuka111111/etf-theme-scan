# 用語集

## AVOID

Step6 が回避候補として分類した bucket。Step7 以降で ENTER に昇格してはいけない。

## BUY

Step6 内部の action。出力 bucket では `ENTER` として扱われる。

## ENTER

Step6 の `picks.ENTER` に入った実行候補。Step10 の通知・watchlist・Dashboard はこの bucket だけを ENTER 候補として扱う。

## ENTER_OK

Step10 の agent checklist が ENTER 候補を実行可能と判定した状態。新しい投資判断ではなく、Step6 の ENTER 候補が運用ルールに合っているかの確認結果。

## NO TRADE

今日は何もしない状態。ENTER 候補がない、risk mode が許可されない、rules が同期していない、blocking flags がある場合などに Step10 で明示される。

## WATCH

監視候補。Step6 が WATCH としたものを Step7 以降で ENTER に昇格してはいけない。

## action

Step6 では `BUY` / `WATCH` / `AVOID`。Step7 の trade action では `ENTER` / `WATCH` / `SKIP` / `EXIT`。

## agent checklist

Step10 が返すチェックリスト。判断はせず、Step6 の ENTER 候補に対して rules 同期、risk mode、blocking flags、env policy などを確認する。

## alert

`out/step10_daily/alerts.jsonl` に append-only で残るイベント。通知送信の有無に関係なく、`RUN_SUMMARY`、`ENTER_ALERT`、`NO_TRADE_NOTICE`、`DEVIATION_*` などを記録する。

## asof_date_utc

判断対象日。Step6 から Step10 までの主キーとして扱う。

## decision_hash

`asof_date_utc` と ENTER symbols から作る hash。Step10 の冪等性や通知重複防止に使う。

## decision_id

判断を識別する ID。明示されていない場合は `decision_hash` から補完される。

## deviation

Step6 の ENTER 候補と Step7 の実行ログが一致しない状態。例は `enter_when_no_trade`、`enter_not_in_enter_candidates`、`enter_on_avoid`。

## env_bias

環境バイアス。`bull` / `neutral` / `bear` などを想定し、`config/rules.yaml` の `env_bias` で score 補正や skip を決める。

## event_id

alert の冪等キー。同じ `event_id` は再実行しても追記・再送しない。

## flags

データ品質、トレンド、環境不一致などの補足シグナル。Step6 では score 補正や WATCH / AVOID 化に使う。

## horizon

スコア閾値や検証 return の期間。`1D`、`5D`、`20D` など。

## latest file

最新参照用のファイル。`decision_latest.json`、`summary_latest.json`、`deviation_latest.json` など。append-only 原則の例外として上書きされる。

## risk_mode

ETF env score から決まる市場環境。`RISK_ON`、`NEUTRAL`、`RISK_OFF`。Step6 の tradable theme 抽出と Step10 checklist で参照する。

## rules_applied

Step6 で適用されたルールの要約。例: `flag_weight:trend_not_strong_for_signal`、`env_adjust:neutral`、`env_skip:bear`。

## rules_hash

`config/rules.yaml` の hash。Step6 の判断時点と Step10 実行時点の rules 同期確認に使う。

## score_adjusted

`score_total` に flags や env_bias の補正を適用した値。Step6 の ENTER / WATCH 判定で threshold と比較する。

## score_total

Step5 dashboard 由来の基本スコア。Step6 では 0-100 scale に正規化して扱う。

## threshold_used

Step6 が使用した horizon 別閾値。例: `20D=80.0`。

## tradable_themes

Step6 が取引可能とみなした theme 一覧。`RISK_OFF` の場合は空。

## watchlist_enter

Step10 が生成する ENTER symbols だけのテキストファイル。TradingView などに貼り付けるための補助出力。
