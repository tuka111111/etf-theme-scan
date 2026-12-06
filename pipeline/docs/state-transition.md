# 状態遷移図

この文書は Step6 から Step10 の状態遷移を示す。状態遷移は運用理解のための図であり、Step7 以降が Step6 の判断を変更してよいという意味ではない。

## Step6 銘柄判断状態

`picks.ENTER` / `picks.WATCH` / `picks.AVOID` は Step6 が確定する。Step10 は `picks.ENTER` だけを ENTER 候補として読む。

```mermaid
stateDiagram-v2
    [*] --> DashboardRow: dashboard.csv row

    DashboardRow --> EtfEnvRow: flags contains etf_env_row
    DashboardRow --> SymbolRow: normal symbol row

    EtfEnvRow --> RiskModeInput: env_score / score
    RiskModeInput --> RiskOn: avg score >= 70
    RiskModeInput --> Neutral: 40 < avg score < 70
    RiskModeInput --> RiskOff: avg score <= 40

    RiskOn --> TradableTheme: env=bull and score>=60
    Neutral --> TradableTheme: env=bull and score>=60
    RiskOff --> NonTradableTheme: tradable_themes=[]

    SymbolRow --> FilteredOut: theme not tradable
    SymbolRow --> FilteredOut: score below min_score
    SymbolRow --> Candidate: theme tradable and score >= min_score

    Candidate --> Avoid: major exclude flag
    Candidate --> RuleApplied: no major exclude flag

    RuleApplied --> Watch: ignored flag
    RuleApplied --> Watch: env action skip
    RuleApplied --> Watch: threshold missing
    RuleApplied --> Watch: score_adjusted < threshold
    RuleApplied --> Watch: watch flag present
    RuleApplied --> BuyInternal: checks passed

    BuyInternal --> EnterBucket: output bucket ENTER
    Watch --> WatchBucket: output bucket WATCH
    Avoid --> AvoidBucket: output bucket AVOID

    EnterBucket --> [*]
    WatchBucket --> [*]
    AvoidBucket --> [*]
    FilteredOut --> [*]
    NonTradableTheme --> [*]
```

## Step7 行動ログ状態

Step7 はユーザーの行動を記録するだけで、Step6 の bucket を変更しない。既存 active 行がある場合は、過去行を書き換えず obsolete 行を追記してから新しい active 行を追記する。

```mermaid
stateDiagram-v2
    [*] --> NewActionRequest: CLI / UI action

    NewActionRequest --> Rejected: invalid action
    NewActionRequest --> Rejected: missing symbol or theme
    NewActionRequest --> Rejected: duplicate active action
    NewActionRequest --> HeaderCheck: valid request

    HeaderCheck --> Rejected: CSV header mismatch
    HeaderCheck --> NoPriorActive: no active row for symbol/date/decision_id
    HeaderCheck --> PriorActiveFound: active row exists

    NoPriorActive --> ActiveAppended: append active row
    PriorActiveFound --> ObsoleteAppended: append obsolete copy of prior active row
    ObsoleteAppended --> ActiveAppended: append new active row

    ActiveAppended --> Active: status=active
    ObsoleteAppended --> Obsolete: status=obsolete

    Active --> [*]
    Obsolete --> [*]
    Rejected --> [*]
```

## Step10 日次運用状態

Step10 は `decision_latest.json` と `trade_actions_*.csv` を読み、summary / deviation / alerts を作る。ENTER か NO TRADE かの表示は Step6 と checklist の確認結果で決まり、Step10 が WATCH を ENTER に昇格することはない。

```mermaid
stateDiagram-v2
    [*] --> LoadInputs

    LoadInputs --> DecisionMissing: decision missing or invalid
    LoadInputs --> DecisionReady: decision ok

    DecisionMissing --> SummaryNoTrade: no_trade.reason=decision missing

    DecisionReady --> EnterCandidatesPresent: picks.ENTER count > 0
    DecisionReady --> EnterCandidatesEmpty: picks.ENTER count = 0

    EnterCandidatesEmpty --> SummaryNoTrade: ENTER candidates = 0
    EnterCandidatesPresent --> AgentChecklist

    AgentChecklist --> SummaryNoTrade: rules mismatch
    AgentChecklist --> SummaryNoTrade: risk mode deny
    AgentChecklist --> SummaryNoTrade: blocking flags
    AgentChecklist --> SummaryNoTrade: env policy deny
    AgentChecklist --> SummaryEnterOk: checks passed

    SummaryNoTrade --> BuildDeviation
    SummaryEnterOk --> BuildDeviation

    BuildDeviation --> DeviationUnknown: observed days < 4 or invalid window
    BuildDeviation --> DeviationOk: deviation_7d < 2
    BuildDeviation --> DeviationWarn: deviation_7d >= 2
    BuildDeviation --> DeviationCritical: deviation_7d >= 4 or score>=6

    DeviationUnknown --> WriteOutputs
    DeviationOk --> WriteOutputs
    DeviationWarn --> WriteOutputs
    DeviationCritical --> WriteOutputs

    WriteOutputs --> AlertsDedup
    AlertsDedup --> AlertSkipped: event_id already exists
    AlertsDedup --> AlertLogged: send disabled or dry operation
    AlertsDedup --> AlertSent: send enabled and webhook ok
    AlertsDedup --> AlertFailed: send enabled and webhook failed

    AlertSkipped --> [*]
    AlertLogged --> [*]
    AlertSent --> [*]
    AlertFailed --> [*]
```

## 逸脱状態

逸脱は Step6 の ENTER 候補と Step7 の実行ログの不一致として扱う。

```mermaid
stateDiagram-v2
    [*] --> CompareDecisionAndTrades

    CompareDecisionAndTrades --> NoDeviation: no trade ENTER outside decision ENTER
    CompareDecisionAndTrades --> EnterWhenNoTrade: decision ENTER empty and trade ENTER exists
    CompareDecisionAndTrades --> EnterNotInCandidates: trade ENTER not in decision ENTER
    CompareDecisionAndTrades --> EnterOnAvoid: trade ENTER in decision AVOID

    EnterWhenNoTrade --> DeviationToday
    EnterNotInCandidates --> DeviationToday
    EnterOnAvoid --> DeviationToday

    NoDeviation --> WindowAggregate
    DeviationToday --> WindowAggregate

    WindowAggregate --> OK: enough observed days and low deviation
    WindowAggregate --> WARN: deviation_7d >= 2
    WindowAggregate --> CRITICAL: deviation_7d >= 4
    WindowAggregate --> UNKNOWN: insufficient observed days

    OK --> [*]
    WARN --> [*]
    CRITICAL --> [*]
    UNKNOWN --> [*]
```

## 状態ごとの禁止事項

- `WatchBucket` から `EnterBucket` への遷移は存在しない。WATCH を ENTER に昇格させない。
- `AvoidBucket` から `EnterBucket` への遷移は存在しない。AVOID を ENTER に昇格させない。
- Step7 の `Active` / `Obsolete` はログ状態であり、Step6 の判断状態ではない。
- Step10 の `SummaryEnterOk` は checklist 通過であり、新しい BUY 判断ではない。
