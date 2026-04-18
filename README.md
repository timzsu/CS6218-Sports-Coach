# Tennis Coach AI

An LLM-native tennis coach that uses PAT 3 (Process Analysis Toolkit) for formal probabilistic verification of tiebreak outcomes. The LLM decides which tools to call and chains them together to answer questions about player matchups, strategy, and coaching.

## Setup

### 1. Install dependencies

```bash
cd codebase
uv sync
uv sync --extra dev   # for pytest
```

### 2. Serve the LLM

Start Qwen3-32B with vLLM (requires GPU server):

```bash
docker run --runtime nvidia --gpus "device=0" -d \
   -v /huggingface:/root/.cache/huggingface \
   -p 8000:8000 \
   --ipc=host \
   vllm/vllm-openai:latest \
   --model Qwen/Qwen3-32B \
   --enable-auto-tool-choice \
   --tool-call-parser hermes
```

If the server is remote, set up an SSH tunnel:

```bash
ssh -L 8000:localhost:8000 user@gpu-server
```

### 3. Configure the LLM endpoint

Copy the example config and fill in your values:

```bash
cp .llm_config.example.yaml .llm_config.yaml
```

Edit `.llm_config.yaml`:

```yaml
base_url: "http://localhost:8000/v1"
api_key: "your-api-key"
model: "Qwen/Qwen3-32B"
timeout_s: 60
chat_path: "/chat/completions"
```

## Usage

Start the interactive chat:

```bash
uv run coach
```

The CLI shows a thinking spinner while the LLM processes, displays each tool call with results as they happen, and renders the final answer with markdown formatting.

## Sample Questions

**Simple prediction:**
- "Who wins a tiebreak between Sinner and Djokovic?"
- "What is Nadal's win probability against Federer in a first-to-10 tiebreak?"

**Player stats:**
- "What are Sinner's serve statistics?"
- "Tell me about Djokovic's playing style and shot patterns."

**Single skill impact:**
- "How much does improving Sinner's deuce-side first serve affect his win rate against Djokovic?"
- "If Nadal reduces his mid-rally unforced errors by 5% against Federer, how does his win chance change?"

**Coaching strategy (multi-step):**
- "How can Sinner beat Djokovic?"
- "Should Sinner focus on improving his serve or his rally game against Djokovic?"
- "Give me a complete analysis of a Nadal vs Federer tiebreak and what Nadal should work on."

Coaching questions trigger multi-step tool chains: the LLM computes a baseline win rate, then probes multiple sensitivity dimensions to find the highest-impact improvements.

## Tools

The LLM has access to three tools:

| Tool | What it does |
|------|-------------|
| `get_player_stats` | Retrieves a player's aggregated statistics (serve %, rally distributions, error rates) from the 2011-2022 dataset |
| `compute_win_rate` | Runs PAT 3 formal verification to compute exact tiebreak win probability |
| `compute_sensitivity` | Measures how much improving one skill dimension changes the win rate |

## Testing

```bash
uv run pytest tests/ -v
```
