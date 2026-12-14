# 8 つの手法

各フォルダは、そのまま 1 人の選手です。`policy.py` の `Policy` クラスが、大会で動く本体です。

| 順位 | フォルダ | 手法 | 大会で動く部分 | 学習・探索に使ったもの |
|---|---|---|---|---|
| 1 | [`pbt/`](pbt) | 集団学習 | `policy.py`・`pbt_net.py`・`pbt_feat.py`・`weights.pt` | `train_pbt.py`（集団学習）・`bc_pretrain.py`（真似で出発点を作る） |
| 2 | [`ppo/`](ppo) | PPO 自己対戦 | `policy.py`・`ppo_model.py`・`ppo_feat.py`・`weights.pt` | `train.py`・`varbots.py`（癖のある練習相手） |
| 3 | [`imitation/`](imitation) | 真似→強化 | `policy.py`・`net.py`・`common.py`・`teacher.py`・`weights.pt` | `train.py`（真似 → 強化が 1 本に） |
| 4 | [`master/`](master) | 手書きの達人 | `policy.py`・`params.json` | `tools/tune2.py`（数値の山登り）・`tools/validate.py` |
| 5 | [`qlearn/`](qlearn) | Q 学習 | `policy.py`・`qcore.py`・`weights.pt` | `train.py`・`league.py`・`spar.py` |
| 6 | [`league/`](league) | リーグ戦 | `policy.py`・`league_core.py`・`main.pt` | `train_league.py`・`bc.py` |
| 7 | [`codeevo/`](codeevo) | コード書き換え AI | `policy.py`・`codeevo_common.py`・`nav_codeevo.pt` | `evo.py`・`pevo.py`・`generations.md`（全世代の記録） |
| 8 | [`search/`](search) | 手書き＋先読み | `policy.py`・`sim.py`・`brain.py`・`*.npz` | `evalb.py`・`timing.py` |

どのフォルダにも、次のファイルがあります。

- `README.md`：担当の AI が書いた手法の説明。工夫したこと、効かなかったこと、学習にかけた時間
- `RESEARCH_JA.md`：リミッター解除のあとに調べた論文やアイデアの記録（一部の手法のみ）
- `selfcheck.txt`：基準ボットとの 256 試合の結果と、考える時間

学習用のスクリプトは記録として残しています。研究室の GPU や大会中のフォルダ構成を前提にしているため、そのままでは動かないものもあります。大会で動く部分（`policy.py` とその部品・重み）は、ルートの `play.py` で動くことを確かめてあります。
