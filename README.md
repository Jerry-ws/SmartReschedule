# SmartReschedule：機台故障時的局部重排

機台故障或插急單時，工廠通常只有兩種選擇：整張排程重排（交期好，但現場被大量打亂），或全部往後順延（現場穩定，但交期變差）。

這個專案的做法是**只修需要修的那一塊**（ARS）：先找出受故障影響的工序，只讓 CP-SAT 重排這些工序，其他工序保持原機台和原順序；如果還有訂單會遲交，再自動擴大範圍。

![排程系統畫面](docs/img/app.png)

## 成果

Brandimarte 標準題目（MK01/04/06/08/09/10）× 15 個測試情境，共 90 組配對。所有方法遇到相同的故障、急單和工時誤差，每次重排的計算時間都是 1 秒。

| ARS 對 | 遲交 | 改動的工序 | 本班內的改動 |
|---|---|---|---|
| 全部重排 | 沒有顯著差異 | **−47%** | **−28%** |
| 經典 match-up | 沒有顯著差異 | −11% | **−20%** |
| 加權穩定法（λ=1） | **−6.7%** | −23% | — |

白話：交期跟全部重排差不多，但現場要改的工作少了將近一半。

另外試了 LightGBM 學習版（每次故障從 8 種修復方式中選一種），在獨立測試集上改動顯著更少，但遲交沒有贏。

## 排程系統

用 FastAPI 做的生產排程網頁，資料是一家軟包裝工廠的公開資料（15 台機台、59 張訂單）：

- 生產看板、甘特圖、派工單、版本紀錄
- 登錄故障或急單後，同時算出「局部重排／全部重排／順延」三個方案並排比較
- 可以鎖定訂單（已備料的單不會被改動）

```powershell
pip install -r requirements.txt
python -m uvicorn app.server:app --port 8011
```

打開 http://localhost:8011 ，按右上角「示範情境」。求解有時間上限，所以每次結果會略有不同。

## 限制

- MK 是標準測試題，不是真實工廠；軟包裝資料沒有故障紀錄，故障和換線時間是假設的。
- 軟包裝只有 10 個情境，結果方向一致但不顯著。
- 全部是模擬，還沒有在產線上使用。

## 重現

```powershell
python -m pytest -q tests
python experiments/run_eval.py mk
python experiments/analyze.py results/eval_mk.csv --target ars_rule
```

主要程式：`src/smartreschedule/solver.py`（CP-SAT 模型）、`policies.py`（ARS 與各對照方法）、`sim.py`（現場執行模擬）、`app/`（排程網頁）。

## 資料來源

- Brandimarte (1993) FJSP benchmark
- Tarigan, M. (2025). *Data for Flexible Packaging Scheduling*. Mendeley Data, DOI 10.17632/h66hb89k6z.1, CC BY 4.0
