# AI usage

AI coding assistants were allowed by the brief. These are the tools I used and what each one did.

## Tools

| Tool | What I used it for |
|---|---|
| Claude Code (Anthropic) | Drafting code, tests and docs from my instructions; running the pipeline, tests and evaluation |
| Claude (Sonnet, chat) | Learning the domain and the stack: the mineral systems approach, positive-unlabelled learning, spatial block cross-validation, Shapley values, FastAPI and MapLibre |
| Google Antigravity | Parts of the modelling work, together with the Ponytail plugin |
| Ponytail plugin (Antigravity and Claude Code) | Keeping changes small, plus code reviews after each part and whole-repo audits; I chose which findings to fix |
| frontend-design skill (design skills repository) | Design guidance while building the map UI |
| Playwright | Automated browser tests of the map: desktop and phone sizes, light and dark, reduced motion |
| Groq, `openai/gpt-oss-120b` | Not a coding tool: the LLM behind the app's AI analyst |

## The map UI

The UI concept was mine: the core idea of the animation, which elements go where, and how each one behaves. I gave the instructions, and it was built with the help of AI. That includes the opening flight from the globe into the study area with the data appearing only after it, the satellite default, the Ecomine branding, a dedicated analyst panel, and the scrolling layer dock with labelled groups. I reviewed each version in the browser and asked for changes until the layout was right.

## My decisions

- The AI/ML track, a 2 km equal-area grid, and counting deposits with a later IOCG group as labels.
- Treating unlabelled cells as unknown, with a 4 km buffer, and monotone constraints for the main model.
- Groq as the analyst's provider, and failing any number the tools did not return.
- Which review and audit findings to fix, and approving the report before it went in.

## Hours (rough)

| Day | Work | Hours |
|---|---|---|
| Tue 1 Dec | Reading the brief and learning the domain; data, grid, labels, features; baseline, models, spatial CV; explanations | ~9 |
| Wed 2 Dec | API and Docker; map UI; AI analyst and its evaluation; UI redesign; reviews and fixes | ~12 |
| Thu 3 Dec | README, fresh-clone and Docker checks, eval re-run, REPORT.md | ~3 |
| Fri 4 Dec | AI_USAGE.md, demo video, final clean-machine check | ~3 |
| | **Total** | **~27** |
