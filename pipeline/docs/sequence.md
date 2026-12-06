# シーケンス図

この文書は Step6 から Step10 までの運用シーケンスを示す。判断ロジックの源泉は Step6 のみであり、Step7 以降は判断を変更しない。

## 日次運用フロー

```mermaid
sequenceDiagram
    autonumber
    actor Human as Human Operator
    participant Step5 as Step5 Dashboard
    participant Config as config/scoring.yaml<br/>config/rules.yaml
    participant Step6 as Step6 Decision
    participant Step7 as Step7 Trade Append
    participant Step10 as Step10 Daily Runner
    participant Dash as Step10 Dashboard
    participant Alerts as alerts.jsonl / Webhook

    Step5->>Step6: dashboard.csv
    Config->>Step6: thresholds / rules
    Step6->>Step6: BUY / WATCH / AVOID を確定
    Step6-->>Step6: decision_YYYY-MM-DD.json / .csv
    Step6-->>Step6: decision_latest.json / .csv

    Human->>Step7: ENTER / WATCH / SKIP / EXIT を記録
    Step6->>Step7: decision_latest.json の内容を参照
    Step7-->>Step7: trade_actions_YYYY-MM-DD.csv に追記

    Step6->>Step10: decision_latest.json
    Step7->>Step10: trade_actions_*.csv
    Config->>Step10: agent rules / alert config
    Step10->>Step10: summary_YYYY-MM-DD.json を生成
    Step10->>Step10: deviation_YYYY-MM-DD.json を生成
    Step10->>Step10: watchlist_enter_YYYY-MM-DD.txt を生成
    Step10->>Alerts: RUN_SUMMARY / ENTER_ALERT / NO_TRADE_NOTICE / DEVIATION_* を冪等追記
    Step10-->>Dash: summary_latest.json / deviation_latest.json
    Dash-->>Human: ENTER または NO TRADE を表示
```

## 週次フィードバックフロー

```mermaid
sequenceDiagram
    autonumber
    actor Human as Human Operator
    participant Decisions as decision_latest.csv / decision log
    participant Prices as prices_<THEME>_1D.csv
    participant Step8 as Step8 Score Validation
    participant Step9 as Step9 Human-in-the-loop
    participant Config as config/scoring.yaml<br/>config/rules.yaml
    participant Step6 as Step6 Decision

    Decisions->>Step8: BUY 判断行
    Prices->>Step8: theme ETF price history
    Step8->>Step8: horizon 別 return を集計
    Step8-->>Human: score_validation.csv / validation_meta.json / rationale
    Human->>Step9: 閾値・flags・env 方針を確認
    Step9-->>Config: scoring.yaml / rules.yaml を更新
    Config->>Step6: 次回日次判断から反映
```

## 判断境界

- Step6 は `picks.ENTER` / `picks.WATCH` / `picks.AVOID` を確定する唯一のステップ。
- Step7 は Step6 の判断を再解釈せず、ユーザーの行動を append-only で残す。
- Step8 は統計検証のみを行い、当日の判断には影響しない。
- Step9 は人間が設定ファイルを調整するフェーズであり、自動で判断を変えない。
- Step10 は read-only 集計、逸脱検知、通知ログ生成を行う。ENTER 候補は Step6 の `picks.ENTER` だけを参照する。
