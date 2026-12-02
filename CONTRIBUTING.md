# Contributing to AI VideoClipper

Thanks for contributing. This project uses a **Pull Request (PR) workflow**: all changes go through a PR into `main`. Direct pushes to `main` are not allowed for collaborators.

---

## Quick rules

- Work on a feature/fix/refactor/docs branch — never commit directly on `main`.
- Open a Pull Request against `main`.
- Wait for owner review and approval before merge.
- Keep commits focused and messages clear.

---

## Branch naming

| Prefix | Use for |
|--------|---------|
| `main` | Stable production branch (protected) |
| `feature/<feature-name>` | New functionality |
| `fix/<issue-name>` | Bug fixes |
| `refactor/<description>` | Code refactoring |
| `docs/<description>` | Documentation only |

Examples: `feature/clip-export`, `fix/caption-overflow`, `docs/setup-guide`

---

## Clone the repository

```bash
git clone https://github.com/little-douma/AI-VideoClipper.git
cd AI-VideoClipper
```

If you already have a clone, confirm the remote:

```bash
git remote -v
# origin  https://github.com/little-douma/AI-VideoClipper.git
```

---

## Create a feature branch

Always start from the latest `main`:

```bash
git checkout main
git pull origin main
git checkout -b feature/my-feature
```

Replace `feature/my-feature` with the correct prefix and a short descriptive name.

---

## Make changes and commit

1. Edit only the files related to your task.
2. Stage and commit:

```bash
git add .
git commit -m "feat: describe the change"
```

### Commit message conventions

Use a short type prefix, then a clear summary:

| Prefix | Meaning |
|--------|---------|
| `feat:` | New feature |
| `fix:` | Bug fix |
| `refactor:` | Internal change with no behavior change |
| `docs:` | Documentation only |
| `chore:` | Tooling, config, or maintenance |

Examples:

```text
feat: add vertical clip export option
fix: prevent caption overflow on long titles
docs: clarify Ollama model setup steps
```

Keep the subject line under ~72 characters. Prefer one logical change per commit when practical.

---

## Push your branch

```bash
git push -u origin feature/my-feature
```

Use the same branch name you created locally. Do **not** push to `main`.

---

## Create a Pull Request

### With GitHub CLI (`gh`)

Install (macOS Homebrew) if needed:

```bash
brew install gh
gh auth login
```

Create the PR:

```bash
gh pr create --base main --head feature/my-feature
```

Follow the prompts for title and description. Or pass them inline:

```bash
gh pr create --base main --head feature/my-feature \
  --title "feat: short summary" \
  --body "What changed and why."
```

### With the GitHub website

1. Open https://github.com/little-douma/AI-VideoClipper
2. After pushing, use **Compare & pull request**
3. Set base: `main`, compare: your branch
4. Fill in title/description and create the PR

---

## Review and approval

1. The repository owner reviews the PR.
2. Address review comments by pushing new commits to the **same branch** (the PR updates automatically).
3. After approval, the owner merges into `main`.
4. Collaborators do not merge their own PRs unless the owner explicitly asks them to.

Suggested PR checklist:

- [ ] Branch name follows the conventions above
- [ ] Changes are limited to the stated goal
- [ ] Commit messages are clear
- [ ] You tested locally when the change affects the pipeline

---

## Sync with the latest `main`

Before starting new work, or when your PR is behind `main`:

```bash
git checkout main
git pull origin main
```

Update your feature branch:

```bash
git checkout feature/my-feature
git merge main
# or: git rebase main
git push
```

Prefer `merge` if you are unsure about rebase. Ask before force-pushing.

---

## Merge conflicts

If Git reports conflicts when merging or updating:

1. Open the conflicted files and resolve the markers (`<<<<<<<`, `=======`, `>>>>>>>`).
2. Keep the correct combined result; remove the markers.
3. Stage and continue:

```bash
git add .
git commit -m "chore: resolve merge conflicts with main"
git push
```

If the conflict appeared during a rebase, follow Git’s rebase continue instructions instead of a normal commit. When stuck, leave the conflicted files as-is, stop, and ask the owner for help — do not run destructive commands (`git reset --hard`, force push) without confirmation.

---

## What not to do

- Do not push directly to `main`.
- Do not force-push to `main`.
- Do not delete the `main` branch.
- Do not commit secrets (API keys, tokens, `.env` with credentials).
- Do not open PRs that mix unrelated features and fixes.

---

## Questions

Open a GitHub Issue or ask the repository owner before large or ambiguous changes.
