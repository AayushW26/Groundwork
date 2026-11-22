# Sample answer: Sam (SRE, incident commander)

> Why did checkout latency spike after yesterday's auth deploy, and which downstream services depend on that token validator?

Generated offline (no API keys, local embedder) with:

```bash
groundwork demo
groundwork ask "Why did checkout latency spike after yesterday's auth deploy, and which downstream services depend on that token validator?" --user sam
```

Sam is the commander of the open incident INC-2291, so he gets time-boxed break-glass access to the incident's services and sees the payments service in the blast radius. Compare with [Alice (checkout team)](sample-answer-alice.md). Timestamps are relative to when the demo world was built, so a fresh run will show different dates. Citation ids such as `[E5]` point at the evidence items returned with the answer (click them in the web console).

---

## Summary
checkout p95_ms rose from 317 ms to 881 ms (+564 ms, +178%) after the auth v2.14.0 deploy (PR #482) at 2026-11-21T14:30:00Z. [E5, E1]
The regression is caused by PR #482; it scored highest in the attribution across the candidate deploys. [E23]

## Root cause
PR #482 ("refresh JWKS on every request (SEC-311) (#482)") removed JwksCache and modified TokenValidator.__init__, TokenValidator.validate. [E10]
Commit message: Removes JwksCache so TokenValidator.validate() calls JwksClient.fetch_keys() on every request, so revoked keys stop working immediately. [E10]
Call rate into auth (jwks_fetch) around 2026-11-21T14:30:00Z: checkout 4 to 436 calls/min (x124); gateway 3 to 4329 calls/min (x1279); orders 4 to 373 calls/min (x106); payments 3 to 398 calls/min (x119). [E22]

## Relevant documentation
- RFC-012: Token validator design › Design › Key caching: reads keys through `JwksCache`, an in-process cache with a **10-minute** TTL [E11] (`CACHE_TTL_SECONDS = 600`). [E11] A cache miss pays the fetch once per instance per ten minutes. [E11]
- RFC-019: Checkout latency SLO › Dependency budgets: token validation (`TokenValidator.validate`), per call — 2 ms [E14] A checkout validates the token three times: at the gateway, in `CheckoutAuth.verify_request` [E14] and in the payments `charge_endpoint`. [E14]
- Runbook: Checkout latency alert › If the regression starts at a deploy: Every service that calls `TokenValidator.validate()` [E15] pays the validation cost, so a slow validator shows up in all of them at once. [E15]

## Timeline
| Time (UTC) | Event |
|---|---|
| 2026-11-21T11:00:00Z | inventory v3.8.1 deployed (PR #479) [E1] |
| 2026-11-21T13:50:00Z | PR #482 merged: refresh JWKS on every request (SEC-311) (#482) [E10] |
| 2026-11-21T14:00:00Z | checkout p95_ms begins to rise (change point) [E2] |
| 2026-11-21T14:30:00Z | auth v2.14.0 deployed (PR #482) [E1] |
| 2026-11-21T14:55:00Z | INC-2291 (SEV2) opened, commander sam [E29] |

## Blast radius
| Service | Owner | Call path | Observed Δ |
|---|---|---|---|
| checkout | checkout | CheckoutAuth.verify_request → TokenValidator.validate (services/checkout/auth_gate.py:14) | +564 ms (317 → 881 ms) [E17] |
| gateway | platform | authenticate → TokenValidator.validate (services/gateway/app.py:13) | +188 ms (87 → 275 ms) [E18] |
| orders | fulfillment | OrderService.get_order → TokenValidator.validate (services/orders/orders.py:20) | +190 ms (142 → 332 ms) [E19] |
| payments | payments | charge_endpoint → TokenValidator.validate (services/payments/charge.py:12) | +186 ms (213 → 399 ms) [E20] |

## Not on the call path
cart stayed flat (63 → 62 ms, -1 ms); inventory stayed flat (48 → 48 ms, +0 ms). [E21]

## Consistency
The call graph and the telemetry agree: predicted to regress checkout, gateway, orders, payments; observed regressed checkout, gateway, orders, payments; matched 4 of 4. [E24]

## Ruled out
inventory v3.8.1 (PR #479) at 2026-11-21T11:00:00Z was 3.0 h before the onset, attribution score 0.18; checkout p95_ms changed +4% around its deploy. [E25]

## Stale documentation
- docs/rfcs/RFC-012-token-validator.md (section RFC-012: Token validator design › Design › Key caching) still references JwksCache, removed in PR #482. [E26]
- docs/rfcs/RFC-012-token-validator.md (section RFC-012: Token validator design › Design › Key caching) still references CACHE_TTL_SECONDS, removed in PR #482. [E27]

## Recommended actions
- Revert or amend PR #482, or restore key caching with a short TTL plus an explicit revocation check, so each validation stops fetching keys.
- Notify the owning teams of the affected services: checkout, fulfillment, payments, platform.
- Update the stale documentation listed above so it matches the code.
- Track the fix on INC-2291 and confirm the call rate returns to baseline.

## Access note
Nothing was withheld for your access level.
You have time-boxed break-glass access for incident INC-2291 covering auth, checkout, gateway, orders, payments; it expires 2026-11-24T14:55:00Z.

---

*Run summary:* `sam · intents ['change_analysis', 'dependency'] · faithfulness 1.0 (22 claims, 0 struck) · 649 ms · fingerprint 7dfa06db9234fff7 · withheld=False · post-filter violations=0`
