# Retail Portfolio Optimizer

## 概要

Retail Portfolio Optimizer は，個人投資家向けに，円建て世界株式投信と日本国債を組み合わせたポートフォリオを構築・検証する Python プロジェクトである．

本プロジェクトでは，投資対象を以下の4資産とする．

- MSCI ACWI に連動する円建て世界株式投信
- 新窓販国債 2年
- 新窓販国債 5年
- 新窓販国債 10年

また，比較対象として，個人向け国債変動10年の適用利率を無リスク金利の代替指標として用いる．

分析の流れは以下である．まず，財務省が公表している国債金利情報からゼロレートカーブを構築する．次に，Nelson-Siegel モデルを用いてゼロレートカーブを3つの金利因子に圧縮し，金利局面を分類する．その後，分類された金利局面ごとに株式投資比率を決定し，残りの投資比率を新窓販国債2年・5年・10年へ配分する．最後に，構築したポートフォリオをバックテストし，株式100%，無リスク資産100%の場合と比較する．

本プロジェクトは，投資助言ではなく，金利局面認識に基づく資産配分モデルの研究・学習を目的とする．

## 分析フロー

本分析は以下の手順で実施する．

1. 国債金利情報からゼロレートカーブを構築する
2. Nelson-Siegel モデルにより金利カーブを `level`, `slope`, `curvature` の3因子に圧縮する
3. 抽出した因子を用いて金利局面を8パターンに分類する
4. 金利局面ごとの ACWI 超過リターンから株式比率を決定する
5. 残りの比率を，新窓販国債2年・5年・10年へ配分する
6. 構築したポートフォリオを月次でバックテストする
7. Portfolio，ACWI100%，RiskFree100% を比較する

## Nelson-Siegel モデルによる金利因子抽出

国債金利情報から構築したゼロレートカーブは，1年から30年まで複数の年限を持つ．そのままでは金利局面を扱いにくいため，Nelson-Siegel モデルを用いて金利カーブを3つの因子に圧縮する．

満期を $\tau$，ゼロレートを $y(\tau)$ とすると，Nelson-Siegel モデルは以下で表される．

```math
y(\tau)
=
\beta_0
+
\beta_1
\frac{1 - e^{-\lambda \tau}}{\lambda \tau}
+
\beta_2
\left(
\frac{1 - e^{-\lambda \tau}}{\lambda \tau}
-
e^{-\lambda \tau}
\right)
```

各パラメータの解釈は以下の通りである．

| パラメータ | 解釈 |
|---|---|
| $\beta_0$ | level．金利カーブ全体の水準 |
| $\beta_1$ | slope．短期金利と長期金利の傾きに関係する成分 |
| $\beta_2$ | curvature．中期ゾーンの盛り上がり・へこみに関係する成分 |
| $\lambda$ | ローディングの形状を決めるハイパーパラメータ |

本プロジェクトでは，$\lambda$ を全期間共通のハイパーパラメータとし，候補値ごとに全期間・全年限の残差平方和を計算する．SSE が最小となる $\lambda$ を採用し，その $\lambda$ を固定したうえで，各日付の $\beta_0, \beta_1, \beta_2$ を最小二乗法により推定する．

```math
SSE(\lambda)
=
\sum_t \sum_{\tau}
\left(
y_t(\tau) - \hat{y}_t(\tau; \lambda)
\right)^2
```

## 金利局面の分類

Nelson-Siegel モデルで抽出した `level`, `slope`, `curvature` を用いて，金利環境を以下の3軸で分類する．

- 金利上昇 / 金利低下
- スティープ化 / フラット化
- 高ボラティリティ / 低ボラティリティ

これにより，金利局面は合計8パターンとなる．

### 金利上昇・金利低下

金利水準は `beta0_level` を用いて定義する．過去20営業日の `level` の変化が正であれば金利上昇，負であれば金利低下とする．

```math
d\_\mathrm{level}_t = \mathrm{level}_t - \mathrm{level}_{t-20}
```

```math
d\_\mathrm{level}_t > 0 \Rightarrow \mathrm{rate\_up}
```

```math
d\_\mathrm{level}_t \leq 0 \Rightarrow \mathrm{rate\_down}
```

### スティープ化・フラット化

Nelson-Siegel の $\beta_1$ は slope factor と解釈される．ただし，本分析で用いる定式化では，$\beta_1$ のローディングは短期年限で大きく，長期年限で0に近づく．

短期極限と長期極限を考えると，以下のようになる．

```math
y(0) \approx \beta_0 + \beta_1
```

```math
y(\infty) \approx \beta_0
```

したがって，長短スプレッドを「長期金利 − 短期金利」と定義すると，以下が成り立つ．

```math
y(\infty) - y(0) \approx -\beta_1
```

つまり，直感的な長短スプレッドに近い量は $\beta_1$ そのものではなく，$-\beta_1$ である．

そのため，本分析では以下のように定義する．

```math
\mathrm{slope} = -\beta_1
```

そして，過去20営業日の `slope` の変化が正であればスティープ化，負であればフラット化とする．

```math
d\_\mathrm{slope}_t = \mathrm{slope}_t - \mathrm{slope}_{t-20}
```

```math
d\_\mathrm{slope}_t > 0 \Rightarrow \mathrm{steepening}
```

```math
d\_\mathrm{slope}_t \leq 0 \Rightarrow \mathrm{flattening}
```

### 高ボラティリティ・低ボラティリティ

金利カーブ全体のボラティリティは，`level`, `slope`, `curvature` の日次変化のローリング標準偏差から作成する．具体的には，60営業日ローリングで各因子の変化の標準偏差を計算し，それらを平均する．

```math
\mathrm{rate\_vol}_t
=
\mathrm{mean}
\left(
\sigma_t(\Delta \mathrm{level}),
\sigma_t(\Delta \mathrm{slope}),
\sigma_t(\Delta \mathrm{curvature})
\right)
```

高ボラティリティ判定の閾値は，過去3年の `rate_vol` の70%分位点とする．ルックアヘッドバイアスを避けるため，判定当日の `rate_vol` は閾値計算に含めず，前日までの分布を用いる．

```math
\mathrm{rate\_vol}_t
\geq
Q_{70\%}(\mathrm{rate\_vol}_{t-1}, \mathrm{rate\_vol}_{t-2}, \dots)
\Rightarrow \mathrm{high\_vol}
```

最終的な金利局面は，例えば以下のように表される．

```text
rate_up_flattening_high_vol
```

これは，金利上昇，フラット化，高ボラティリティを意味する．

## 株式比率の決定

株式比率は，金利局面ごとの ACWI 超過リターンに基づいて決定する．

まず，ACWI の日次リターンから無リスク金利の日次換算値を差し引き，日次超過リターンを計算する．

```math
r^{\mathrm{excess}}_t = r^{\mathrm{ACWI}}_t - r^{\mathrm{rf}}_t
```

ここで，$r^{rf}_t$ は個人向け国債変動10年の年率利率を日次換算したものである．

次に，各金利局面ごとに翌営業日の超過リターンを集計する．ただし，局面ごとのサンプル数にはばらつきがあり，単純な局面平均だけを使うと推定誤差が大きくなりやすい．そのため，本分析では局面平均と全体平均を可変 shrinkage により混合する．

局面 $s$ のサンプル数を $n_s$，shrinkage パラメータを $k$ とすると，局面平均に掛ける重みを以下で定義する．

```math
w_s = \frac{n_s}{n_s + k}
```

shrinkage 後の期待超過リターンは，以下である．

```math
\mu_s^{\mathrm{shrunk}}
=
w_s \mu_s
+
(1 - w_s)\mu_{\mathrm{all}}
```

サンプル数が多い局面では局面平均を重視し，サンプル数が少ない局面では全体平均へ寄せる．

そのうえで，1リスク資産・1無リスク資産の平均分散最適化の解析解を用いて，株式比率を決定する．

効用関数を以下とする．

```math
U(w)
=
w\mu
-
\frac{\gamma}{2}w^2\sigma^2
```

ここで，$w$ は株式比率，$\mu$ は shrinkage 後の期待超過リターン，$\sigma$ は局面別超過リターンのボラティリティ，$\gamma$ はリスク回避度である．

この効用を $w$ で最大化すると，一階条件は以下となる．

```math
\frac{\partial U}{\partial w}
=
\mu - \gamma w\sigma^2
=
0
```

したがって，最適株式比率の解析解は以下である．

```math
w^{*}
=
\frac{\mu}{\gamma\sigma^2}
```

本プロジェクトでは，この値に上下限を設け，最終的な株式比率とする．

## 債券年限配分

株式比率を決定した後，残りの投資比率を新窓販国債2年・5年・10年へ配分する．

債券年限配分では，過去データから直接最適化するのではなく，金利局面に応じた外生的なスコア表を用いる．各局面要素ごとに，2年・5年・10年へ合計10点を割り振る．

基本的な考え方は以下である．

| 局面要素 | 2年 | 5年 | 10年 | 考え方 |
|---|---:|---:|---:|---|
| 金利上昇 | 高 | 中 | 低 | 長期債の価格下落リスクを抑える |
| 金利低下 | 低 | 中 | 高 | 長期債の価格上昇効果を取りに行く |
| スティープ化 | 高 | 中 | 低 | 長期金利上昇リスクを避ける |
| フラット化 | 中 | 低 | 中 | 短期と長期を組み合わせるバーベル的発想 |
| 高ボラ | 高 | 低 | 低 | 金利変動リスクを抑え短期債中心 |
| 低ボラ | 低 | 中 | 高 | 年限リスクを取りやすい環境とみなす |

投資判断日の局面が，たとえば以下であったとする．

```text
rate_up_flattening_high_vol
```

この場合，金利上昇，フラット化，高ボラティリティの3つの局面要素のスコアを合計する．各軸10点であるため，合計スコアは30点となる．その後，2年・5年・10年の合計スコア比率に応じて，債券ラダー内の配分を決定する．

```math
\mathrm{bond\_weight}_i
=
\frac{\mathrm{score}_i}{\mathrm{score}_{2Y} + \mathrm{score}_{5Y} + \mathrm{score}_{10Y}}
```

最終的なポートフォリオ比率は，株式比率を除いた残りを債券ラダーに配分することで得られる．

```math
\mathrm{portfolio\_weight}_i
=
(1 - \mathrm{equity\_weight})
\times
\mathrm{bond\_weight_i}
```

この債券年限配分は，統計的な最適化ではなく，金利局面に対する投資判断を明示的に反映するための外生スコアリングである．したがって，スコア表は将来的に改善余地の大きい部分である．

## バックテスト

バックテストでは，投資判断日を2023年12月末とし，その時点で認識された金利局面に基づいてポートフォリオを構築する．その後，2024年1月末から2026年3月末まで，月次でパフォーマンスを評価する．

比較対象は以下の3つである．

| 戦略 | 内容 |
|---|---|
| Portfolio | 金利局面に基づいて構築したポートフォリオ |
| ACWI100 | 全額を ACWI に投資 |
| RiskFree100 | 全額を無リスク金利で運用 |

パフォーマンス指標として，以下を確認する．

- 累積リターン
- 年率リターン
- 年率ボラティリティ
- シャープレシオ
- 最大ドローダウン

債券については，価格変化だけでなく，クーポンを考慮した利息込み価格を用いる．受け取ったクーポンは無リスク金利で再投資したものとして，以下の系列を作成する．

- `JGB2Y_total_price`
- `JGB5Y_total_price`
- `JGB10Y_total_price`

これにより，株式の基準価額変化と債券の利息込みリターンを同じ枠組みで比較する．

## リポジトリ構成

```text
Retail-Portfolio-Optimizer/
├─ notebooks/
│  └─ main.ipynb
├─ src/
│  ├─ backtest.py
│  ├─ bond_allocation.py
│  ├─ data.py
│  ├─ date.py
│  ├─ equity_allocation.py
│  ├─ nelson_siegel.py
│  ├─ perforamnce.py
│  ├─ regime.py
├─ data/
├─ README.md
└─ requirements.txt
```

## 実行方法

必要なライブラリをインストールする．

```bash
pip install -r requirements.txt
```

Notebook を開き，上から順に実行する．

```bash
jupyter notebook
```

## 今後の改善余地

本プロジェクトは，金利局面を明示的に認識したポートフォリオ構築のプロトタイプである．今後の改善余地としては，以下が挙げられる．

- 債券スコア表を外生的に与えるのではなく，過去データから推定する
- 株式比率を月次でリバランスする
- 債券ラダー配分も局面ごとに定量的に検証する
- 取引コスト，税金，売買制約を考慮する
- Nelson-Siegel 以外の金利モデルと比較する
- 金利局面分類の閾値を検証・改善する
- より長期間の新窓販国債価格データを整備する

## Disclaimer

This project is intended for research and educational purposes only.  
It does not constitute investment advice or a recommendation to buy or sell any financial instruments.