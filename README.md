# etf-volatility-harvest
Volatility Harvest Strategy With ETF

## Runtime modes

The algo is controlled by `APP_STATE=LIVE|PAPER|OBSERVE`.

- `LIVE`: compute signals and submit trades.
- `PAPER`: compute signals and simulate intended orders, but do not submit trades.
- `OBSERVE`: compute signals, allocations, and target portfolio output, but remain read-only.

`LIVE_TRADE` is still accepted as a backward-compatible fallback when `APP_STATE` is unset:

- `LIVE_TRADE=True` maps to `APP_STATE=LIVE`
- `LIVE_TRADE=False` maps to `APP_STATE=PAPER`

### Scheduling behavior

This algo respects the normal rebalance/drift logic in `LIVE` and `PAPER`.

In `OBSERVE`, it forces strategy computation on every run so reporting always shows the current ETF allocation mix, while still avoiding account-changing writes.

### Mode-specific output

- `LIVE` and `PAPER` output target position diffs / intended orders.
- `OBSERVE` outputs ETF portfolio allocation percentages and target exposure percentages.

### Read-only behavior in OBSERVE

- No order submission
- No account-changing broker writes
- No external execution-intent sync upload
- Exported JSON is marked with `app_state="OBSERVE"` and `trade_today=false`
