# BTP app

The BTP web app talks only to the present-finder HTTP service. It never talks
to Cyberwave.

The service contract is documented here:

- [`docs/contract.md`](../docs/contract.md)
- [`docs/openapi.json`](../docs/openapi.json)
- [`docs/CHANGES_FOR_BTP.md`](../docs/CHANGES_FOR_BTP.md)

## Start the mock

From the repository root, with the Python package installed:

```bash
python -m finder.mock
```

Default bind: `http://127.0.0.1:8000`.

## Required variables

| Variable | Meaning |
|---|---|
| `AGENT_BASE_URL` | Base URL of the finder service, for example `http://127.0.0.1:8000` |
| `AGENT_TOKEN` | Bearer token sent as `Authorization: Bearer <token>` |

`AGENT_TOKEN` belongs in the app backend. Never put the token in the browser.
