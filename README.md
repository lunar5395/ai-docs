# AI Docs

Offline documentation for CatBoost, LightGBM, Matplotlib, NumPy, OpenCV, pandas, Pillow, Python, PyTorch, scikit-learn, torchvision, tqdm, Transformers and XGBoost: the latest stable release of each, copied from its official site and shown exactly as it looks there. Only documentation is kept (see `_scripts/prune_nondocs.py`, based on the IOAI 2026 rules on allowed documentation websites).

## Start

```bash
~/ai-docs/serve.sh          # or: ~/ai-docs/serve.sh 9000  for another port
```

Open **http://localhost:8000/** in your browser. Stop the server with `Ctrl+C`.

## Search

- Type in the sidebar box (press `/` from anywhere) to search **every library at once**: functions, classes, methods, guides and tutorial sections.
- `↑` `↓` move through results, `Enter` opens one, `Esc` clears the search.
- **One library only:** start with its name, e.g. `pandas merge` or `torch conv`. Or type the name and press `Tab`. `Backspace` on an empty box removes the scope.
- **Aliases:** `np.`, `pd.`, `plt.`, `nn.`, `F.`, `tv.`, `lgb.`, `hf.` expand to the full module names (`np.linalg.svd`, `pd.read_csv`, `plt.subplots`, `nn.Conv2d`, `F.relu`, `tv.models`, `lgb.train`, `hf.AutoModel`).

## Browse

- With the search box empty, the sidebar lists the libraries. Expand one to browse its Guides, Classes, Functions, Methods and so on.
- Every page looks as on its official site, with its own layout, styles and logo. Controls that can't work here are removed (`_scripts/remove_dead_ui.py`): CatBoost and Hugging Face search, version menus, links to other sites in menus and footers, feedback forms, dead downloads and so on. Stylesheets, fonts, scripts and images come from the copy, so pages look the same offline.
- Links stay inside this set. A link to another library's official docs opens the local copy (e.g. NumPy links in scikit-learn), and links to anything else (other websites, pages that aren't here) are plain text. Analytics, ads, chat widgets and other outside requests are removed.
- **☀ / ☾** (top right) switches light and dark mode for the hub and every library. It starts with your system's setting and remembers your choice. Sites with a dark theme of their own use it; the others (LightGBM, XGBoost, torchvision, the Java docs) are shown with inverted colours, pictures unchanged.
- **Open ↗** opens the current page on its own in a new tab.
- The address bar tracks the page you're on, so bookmarks and the back button work.

## Publish (GitHub Pages)

Live at **https://lunar5395.github.io/ai-docs/**. Pages serves at most 1 GB per site, so the docs are split over five repos: `ai-docs` (hub and most libraries), `ai-docs-pytorch`, `ai-docs-transformers`, `ai-docs-matplotlib` (Matplotlib and scikit-learn) and `ai-docs-opencv`. On `*.github.io` the hub loads each library from its repo. Locally everything still comes from this folder.

To update to new releases: `_scripts/update_docs.sh` downloads into `~/ai-docs-new/`; OpenCV comes from the `opencv-<version>-docs.zip` asset of its GitHub release (docs.opencv.org blocks automated downloads), with `opencv.tag` kept in `_scripts/` for the search index; then run `fix_assets.py`, `localize_external.py`, swap the folders in, run `prune_nondocs.py --apply`, `fix_links.py --apply` (keeps links inside the set), `fix_searchindex.py --apply` (drops removed pages from each site's own search), `fix_errors.py --apply` (script errors, failed loads and broken pictures), `remove_dead_ui.py --apply` (menus, buttons and links that can't work here), `build_hf_nav.py --apply` (working contents menu for Transformers), `fix_catboost.py` (CatBoost's viewer app would otherwise rewrite the address and break its links), `build_index.py`, and `check_assets.py`.

To publish changes:

```bash
python3 ~/ai-docs/_scripts/build_publish.py --push   # refreshes ~/ai-docs-publish/<repo>/ and force-pushes each repo as one commit
```

Each publish replaces the repos' history with a single commit, so GitHub stores only the current version.
