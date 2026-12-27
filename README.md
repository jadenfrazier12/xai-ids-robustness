Open `README.md` in VS Code (`code README.md`) and paste the printed table and explanation stability numbers under `## Results`.

---

### 4. Push to GitHub

1. Create a new **public** repo on GitHub named `xai-ids-robustness` (leave it empty—no README or `.gitignore`).
2. Run (replace `<your-username>` with your GitHub username):

```powershell
git init
git add .
git commit -m "Initial commit: PyTorch IDS adversarial robustness & XAI benchmark"
git branch -M main
git remote add origin https://github.com/<your-username>/xai-ids-robustness.git
git push -u origin main
