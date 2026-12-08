# Multi-Agent Insurance Support System

[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![EggAI SDK](https://img.shields.io/badge/Built%20with-EggAI-orange?style=for-the-badge)](https://github.com/eggai-tech/eggai)

A production-ready reference architecture for building enterprise AI agent
systems. Features 7 collaborating agents, 8 classifier strategies, RAG-powered
document search, and full observability.

![Chat UI Screenshot](https://raw.githubusercontent.com/eggai-tech/EggAI/refs/heads/main/docs/docs/assets/support-chat.png)

## Quick Start

```bash
# Clone and start (one command!)
git clone git@github.com:eggai-tech/eggai-demo.git
cd eggai-demo
make start
```

Open **http://localhost:8000** and start chatting.

> **Note:** Runs completely locally with LM Studio - no cloud services or API
> keys required!

## What This Demo Shows

| Feature                     | Description                                                    |
| --------------------------- | -------------------------------------------------------------- |
| **7 Collaborating Agents**  | Triage, Billing, Claims, Policies, Escalation, Audit, Frontend |
| **9 Classifier Strategies** | Compare LLM, fine-tuned, and neural network approaches (v0-v8) |
| **RAG Document Search**     | Vespa-powered hybrid search (70% semantic + 30% keyword)       |
| **Production Patterns**     | Health checks, observability, message-driven architecture      |
| **Full Observability**      | Grafana dashboards, distributed tracing, metrics               |

## Architecture at a Glance

```
User (WebSocket) → Frontend Agent → Triage Agent → Specialized Agent → Response
                                         │
                                    Classifier
                                    (v0-v8: pick your strategy)
```

**Message Flow:**

1. User sends message via WebSocket to **Frontend**
2. **Triage** classifies intent using configurable classifier (v0-v8)
3. Routes to specialized agent: **Billing**, **Claims**, **Policies**, or
   **Escalation**
4. **Audit** monitors all interactions for compliance
5. Response streams back to user

## Commands

| Command       | Description                                |
| ------------- | ------------------------------------------ |
| `make start`  | Start everything (infrastructure + agents) |
| `make stop`   | Stop agents                                |
| `make health` | Check service health                       |
| `make test`   | Run tests                                  |
| `make help`   | Show all commands                          |

## Explore the Codebase

### Entry Points

| Want to...            | Start here                                                     |
| --------------------- | -------------------------------------------------------------- |
| Understand the system | [docs/system-architecture.md](docs/system-architecture.md)     |
| See how agents work   | [agents/triage/agent.py](agents/triage/agent.py)               |
| Compare classifiers   | [agents/triage/classifiers/](agents/triage/classifiers/)       |
| Add a new agent       | [docs/building-agents-eggai.md](docs/building-agents-eggai.md) |
| Configure RAG search  | [docs/agentic-rag.md](docs/agentic-rag.md)                     |

### Code Organization

```
├── agents/                    # AI agents (self-contained modules)
│   ├── frontend/             # WebSocket gateway + chat UI
│   ├── triage/               # Classification and routing
│   │   ├── agent.py          # Message handler
│   │   ├── classifiers/      # 9 classifier strategies (v0-v8)
│   │   └── dspy_modules/     # DSPy-based classifiers
│   ├── billing/              # Payment inquiries
│   ├── claims/               # Claim processing
│   ├── policies/             # RAG-powered policy search
│   ├── escalation/           # Complex issue handling
│   └── audit/                # Compliance monitoring
├── libraries/                 # Shared utilities
│   ├── communication/        # Kafka channels
│   ├── observability/        # Logging, tracing, metrics
│   └── ml/                   # DSPy, MLflow integration
├── config/                    # Configuration
│   └── defaults.env          # Sensible defaults (works out of box)
├── scripts/                   # Startup utilities
│   ├── start.py              # One-command startup
│   ├── stop.py               # Graceful shutdown
│   └── health_check.py       # Service health checks
└── docs/                      # Documentation
```

## Classifier Comparison

The triage agent supports 9 classification strategies. Select via
`TRIAGE_CLASSIFIER_VERSION`:

| Version | Type              | Latency | API Call | Training |
| ------- | ----------------- | ------- | -------- | -------- |
| **v0**  | Minimal prompt    | ~500ms  | Yes      | No       |
| **v1**  | Enhanced prompt   | ~600ms  | Yes      | No       |
| **v2**  | COPRO optimized   | ~500ms  | Yes      | One-time |
| **v3**  | Few-shot MLflow   | ~50ms   | No       | Yes      |
| **v4**  | Zero-shot COPRO   | ~400ms  | Yes      | One-time |
| **v5**  | Attention network | ~20ms   | No       | Yes      |
| **v6**  | OpenAI fine-tuned | ~300ms  | Yes      | Yes      |
| **v7**  | Gemma fine-tuned  | ~100ms  | No       | Yes      |
| **v8**  | RoBERTa LoRA      | ~50ms   | No       | Yes      |

**Default:** v4 (configured in `config/defaults.env` — best balance of accuracy
and simplicity)

```python
# Using the unified classifier interface
from agents.triage.classifiers import get_classifier, list_classifiers

classifier = get_classifier("v4")
result = classifier.classify("User: What's my bill?")
print(result.target_agent)  # BillingAgent

# Compare all classifiers
for info in list_classifiers():
    print(f"{info.version}: {info.name}")
```

## Infrastructure Services

| Service          | URL                   | Description         |
| ---------------- | --------------------- | ------------------- |
| Chat UI          | http://localhost:8000 | Main application    |
| Redpanda Console | http://localhost:8082 | Message queue UI    |
| Vespa            | http://localhost:8080 | Vector search       |
| Temporal UI      | http://localhost:8081 | Workflow monitoring |
| MLflow           | http://localhost:5001 | Experiment tracking |
| Grafana          | http://localhost:3000 | Dashboards (Keycloak login) |
| Prometheus       | http://localhost:9090 | Metrics             |

## Authentication (Keycloak)

The compose stack runs Keycloak at http://localhost:8180 (admin console
login `admin`/`admin`), with realm `insurance` imported from
`keycloak/realm-export.json`. Demo users, all with password `insurance`:

| User    | Policy   | Admin |
| ------- | -------- | ----- |
| `john`  | A12345   | No    |
| `jane`  | B67890   | No    |
| `alice` | C24680   | Yes   |

Each agent only reads its own prefixed Keycloak settings
(`FRONTEND_KEYCLOAK_URL`, `TRIAGE_KEYCLOAK_URL`, `POLICIES_KEYCLOAK_URL`,
`BILLING_KEYCLOAK_URL`, `CLAIMS_KEYCLOAK_URL`, `ESCALATION_KEYCLOAK_URL`).
Leaving them empty disables authentication everywhere; copying
`.env.example` to `.env` turns enforcement on. On kind, set
`KIND_KEYCLOAK=false` to remove Keycloak from the cluster.

Grafana logs in through the same realm (client `insurance-grafana`, secret
`INSURANCE_GRAFANA_CLIENT_SECRET`): `alice` gets the Grafana `Admin` role via
`insurance-admin`, `john` and `jane` are `Viewer`. On kind, the local
`admin`/`admin` stays usable for the Grafana HTTP API over basic auth.

Behind an AI gateway, set `<PREFIX>GATEWAY_AUDIENCE=foundry-ai` (chart value
`gateway.audience`): each agent then exchanges the user's token for that
audience once per run, with its own client secret
(`<PREFIX>KEYCLOAK_CLIENT_SECRET`), and sends it as the bearer on every model
and MCP call.

Some gateways identify an agent by the ServiceAccount token of its pod. For
such a gateway, set `GATEWAY_TOKEN_FILE` (no prefix) to the path of the
projected token, and leave `<PREFIX>GATEWAY_AUDIENCE` empty. Each agent then
reads the file on every model and MCP call and sends the token as the bearer.
The agent makes no token exchange for the gateway.

Realm edits in `keycloak/realm-export.json` do not re-import into an
already-running Keycloak. To pick them up:

```bash
# Docker Compose
docker compose rm -sf keycloak grafana && docker compose up -d keycloak grafana

# kind
make kind-infra
kubectl -n eggai-demo rollout restart deploy/keycloak
```

## Configuration

Configuration uses a 3-layer approach:

1. **`config/defaults.env`** - Sensible defaults (committed, works out of box)
2. **`.env`** - Local overrides (gitignored)
3. **Environment variables** - Runtime overrides

Key settings:

```bash
# Classifier selection
TRIAGE_CLASSIFIER_VERSION=v4

# LLM provider (default: local LM Studio)
TRIAGE_LANGUAGE_MODEL=lm_studio/gemma-3-12b-it-qat

# Or use OpenAI
# TRIAGE_LANGUAGE_MODEL=openai/gpt-4o-mini
# OPENAI_API_KEY=sk-...
```

A model sometimes ends its reply before the last output field. The agent
cannot read such a reply and answers with an error. To let the agent send the
request again, set `<PREFIX>LANGUAGE_MODEL_PARSE_RETRIES` to the number of
retries, from 0 to 5. The default is 0: one model call for each prediction.

## Requirements

- **Python** 3.11+
- **Docker** and Docker Compose
- **uv** (recommended) or pip
- **LM Studio** (for local models) or OpenAI API key

## Development

```bash
# Run tests
make test

# Run with coverage
make test-coverage

# Lint code
make lint

# Auto-fix lint issues
make lint-fix

# Full reset (removes all data)
make full-reset
```

## Running on Kubernetes (kind)

`make start` runs the stack with Docker Compose. For a closer approximation of a
real deployment the same Helm chart can run in a local [kind](https://kind.sigs.k8s.io/) cluster.

### 1. Start LM Studio on the host

The cluster reaches LM Studio on your machine, so it must serve on all
interfaces — bound to `127.0.0.1` it is unreachable from inside a pod.

```bash
lms server start --bind 0.0.0.0 --port 1234
lms get   # select a model to download, e.g. google/gemma-3-4b
lms load  # load a model interactively
lms ps    # confirm it is loaded
```

Put the model id from that last command into `kind/values-kind.yaml`, keeping
the `lm_studio/` prefix, for example: `LANGUAGE_MODEL: "lm_studio/google/gemma-3-4b"`

On macOS you will be prompted to allow incoming connections the first time —
accept it, or the cluster cannot reach the server.

### 2. Bring up the cluster

```bash
make kind-up       # create the cluster + local image registry
make kind-deploy   # build, push, and deploy the whole stack
make kind-down     # delete the kind cluster (registry survives, keeping its layer cache)
```

Open **http://chat.eggai.localhost** and start chatting.

> **macOS:** with OrbStack the LM Studio host auto-detection works. With
> Docker Desktop or Colima it resolves to the VM rather than your Mac, so pass
> the address explicitly:
>
> ```bash
> make kind-deploy KIND_LLM_HOST_IP=$(ipconfig getifaddr en0)
> ```
>
> On Colima, give the VM headroom before `make kind-up`
> (`colima start --cpu 6 --memory 12 --disk 100`) and run the lighter stack:
> `make kind-deploy KIND_PROMETHEUS=false KIND_TEMPO=false`.

> **Linux:** a default-deny firewall (Omarchy's ufw, for example) silently drops
> traffic from pods to LM Studio on the host and every LLM call times out.
> Allow the kind Docker network once, using the IPv4 subnet shown by
> `docker network inspect kind`:
>
> ```bash
> sudo ufw allow in proto tcp from 172.18.0.0/16 to any port 1234 comment eggai-kind-llm
> ```

> **LM Studio on another machine:** start it there with `--bind 0.0.0.0`, open
> its firewall to your LAN, and deploy with `KIND_LLM_HOST_IP=<its LAN IP>`.

### 3. Everything else

```bash
make help          # all kind-* targets and component toggles
```

Each component is a toggle — setting one to `false` uninstalls it, so the
cluster always matches the flags:

```bash
make kind-deploy KIND_PROMETHEUS=false KIND_TEMPO=false
```

Manifests and values files live in [`kind/`](kind/). Requires `kind`, `kubectl`,
and `helm`.

## Documentation

- [System Architecture](docs/system-architecture.md)
- [Agent Capabilities](docs/agents-overview.md)
- [Multi-Agent Communication](docs/multi-agent-communication.md)
- [Building Agents](docs/building-agents-eggai.md)
- [RAG with Vespa](docs/agentic-rag.md)
- [Classifier Guide](docs/advanced-topics/agent-optimization.md)
- [Deployment Guide](docs/advanced-topics/multi-environment-deployment.md)

## License

MIT
