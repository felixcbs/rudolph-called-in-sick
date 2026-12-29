<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" width="340" alt="Rudolph Called in Sick. Go2 takes the night shift">
  </picture>
  <br><sub>built with Cyberwave</sub>
</p>

Rudolph called in sick on the busiest night of the year, and a Unitree Go2 is covering his shift in Santa's plant. Ask for an item in chat, and the robot searches the simulated plant for it and reports back with a photo. Along the way, it keeps an eye out for anything else that looks wrong.

<p align="center">
  <a href="https://youtu.be/zfBdsiqxgMY"><img src="https://img.youtube.com/vi/zfBdsiqxgMY/hqdefault.jpg" width="480" alt="Watch the animated film on YouTube"></a>
  <br>
  <a href="https://youtu.be/zfBdsiqxgMY">Animated film (33 s)</a>
  <!-- add when it exists: &nbsp;|&nbsp; <a href="...">Demo video, recorded in the simulation</a> -->
</p>

## Why

Stock records and shop floors drift apart. Items get moved without anyone booking it, and sooner or later somebody has to go looking for them. We want a robot to do that walk: find the item, take a photo and prepare the correction, so that a person only has to check and approve it.

A robot that is already walking through the plant can also notice other problems: a container has fallen over, a fire extinguisher is missing, an emergency exit is blocked. It should report these to EHS (environment, health and safety), even if nobody asked about them.

## How it works

1. You ask for an item or an order in chat.
2. An AI agent looks up the recorded location and plans the search.
3. The Go2 walks from area to area and takes photos, which a vision model checks for the item and for anything out of place.
4. If something looks wrong, such as a barrel lying on its side, the agent reports it in chat, even if you only asked for the item.
5. If the item turns up in a different place, the agent proposes a correction with the photo attached.
6. You approve or reject it.

The agent knows the areas of the plant, but [not where objects are](docs/what-is-known.md).

## Target architecture

Users work in an app on SAP Business AI Platform. Orders and stock live in SAP S/4HANA, where approved corrections are posted. Safety findings show up in the same app and go to EHS. The agent runs in a separate finder service close to the robot, where it can react to photos and events during a walk. Stop commands skip the language model and go straight to the Go2.

```mermaid
flowchart TB
  Models["Language and<br/>vision models"]

  subgraph sap["SAP Business AI Platform"]
    Web["App: chat, photos,<br/>findings"]
    Gate["Approval<br/>by a person"]
  end

  subgraph erp["SAP S/4HANA"]
    Stock["Orders and stock"]
  end

  EHS["EHS team"]

  subgraph service["Finder service"]
    Session["Chat session<br/>chat_session.py"]
    Agent["LangGraph agent<br/>agent_graph.py"]
    Tools["Tools: walk, look,<br/>read record, propose<br/>agent_tools.py"]
  end

  subgraph cyberwave["Cyberwave"]
    Robot["Go2, camera,<br/>navigation"]
  end

  Models -->|"next step"| Agent
  Models -->|"photo results"| Tools
  Web <-->|"HTTP API"| Session
  Web -->|"proposal"| Gate
  Web -->|"read stock"| Stock
  Gate -->|"post change"| Stock
  Web -->|"safety findings"| EHS
  Session -->|"events"| Agent
  Agent --> Tools
  Tools -->|"walk, photo"| Robot
  Session -->|"stop"| Robot

  classDef own fill:#1f56c4,color:#fff,stroke:#1f56c4
  classDef ext fill:#a9c0ee,color:#14244a,stroke:#7c8fb8
  classDef human fill:#1d7a4f,color:#fff,stroke:#1d7a4f
  class Web,Session,Agent,Tools own
  class Stock,Models,Robot,EHS ext
  class Gate human
  style sap fill:transparent,stroke:#7c8fb8
  style erp fill:transparent,stroke:#7c8fb8
  style service fill:transparent,stroke:#7c8fb8
  style cyberwave fill:transparent,stroke:#7c8fb8
```

This repository contains the finder service in `python/`. For now, a local web page takes the place of the SAP app and `python/data/stock.json` the place of S/4HANA. The page already uses the [HTTP API](docs/contract.md) intended for the app.

## Quick start

You need macOS for the demo script, Python 3.12, [uv](https://docs.astral.sh/uv/), a Cyberwave account with a Go2 environment, and an OpenAI-compatible model endpoint.

```bash
cd python
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
```

Set these variables in `.env`:

| Variable | Purpose |
|---|---|
| `CYBERWAVE_API_KEY` | Cyberwave access |
| `CYBERWAVE_PLANT_ENVIRONMENT_ID`, `CYBERWAVE_PLANT_TWIN_ID` | Go2 environment that the demo copies, and its robot |
| `FINDER_API_TOKEN` | Token for the HTTP API, choose your own |
| `VLM_BASE_URL`, `VLM_API_KEY`, `VLM_MODEL` | Model endpoint and vision model |
| `AGENT_MODEL` | Model for the agent, optional |

Start the demo:

```bash
./scripts/record_demo.sh
```

The script copies the environment, builds the plant in the copy and starts a simulation of up to 15 minutes. When it prints `READY`, open <http://127.0.0.1:8000> and write, for example:

> Order 2412 is waiting for the blue present with the white ribbon.

Ctrl+C ends the demo and the simulation. An approved change stays in `python/data/stock.json`. Run `git checkout python/data/stock.json` to reset it.

Run the tests, no simulation needed:

```bash
pytest
```

## Status

We have completed a first full search in our demo plant, from the chat message to the proposed correction ([results](docs/RESULTS.md)). Next, we will run the search in [four more layouts](python/halls/test-series) with different rooms and doors.

Success rate across all layouts: tbd

<!-- Screenshot from the simulation, at most 640 px wide. -->

Known limits:

- So far we have only tested in simulation, with simply rendered scenes.
- The simulator provides the exact robot position, and there is no obstacle detection yet.
- The vision model sometimes misidentifies objects.
- Of the safety findings, only a fallen barrel has been tested. Reports appear in the chat and are not sent to EHS yet.

The roadmap is in [`TODO.md`](TODO.md).

## Credits and license

By Felix Aller and Ilyesse Hettenbach. Licensed under [Apache 2.0](LICENSE).

The film is an animated illustration ([source](docs/film/index.html)). Third-party material is listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
