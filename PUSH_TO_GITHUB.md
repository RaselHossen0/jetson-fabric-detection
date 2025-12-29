# 🚀 How to Push to GitHub

Your repository is initialized and ready to push! Follow these steps:

## Option 1: Create New Repository on GitHub (Recommended)

### Step 1: Create Repository on GitHub

1. Go to [GitHub](https://github.com) and sign in
2. Click the **"+"** icon in the top right → **"New repository"**
3. Repository name: `jetson-fabric-detection` (or your preferred name)
4. Description: `Real-time fabric defect detection using YOLOv8 and TensorRT on Jetson Nano`
5. Choose **Public** or **Private**
6. **DO NOT** initialize with README, .gitignore, or license (we already have these)
7. Click **"Create repository"**

### Step 2: Push Your Code

Run these commands in your terminal:

```bash
cd /Users/md.raselhossen/Downloads/jetson_fabric_detection/codes/codes

# Add remote repository (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/jetson-fabric-detection.git

# Push to GitHub
git branch -M main
git push -u origin main
```

**If using SSH instead of HTTPS:**
```bash
git remote add origin git@github.com:YOUR_USERNAME/jetson-fabric-detection.git
git push -u origin main
```

---

## Option 2: Push to Existing Repository

If you already have a GitHub repository:

```bash
cd /Users/md.raselhossen/Downloads/jetson_fabric_detection/codes/codes

# Add your existing repository as remote
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# Push to GitHub
git branch -M main
git push -u origin main
```

---

## Option 3: Using GitHub CLI (gh)

If you have GitHub CLI installed:

```bash
cd /Users/md.raselhossen/Downloads/jetson_fabric_detection/codes/codes

# Create and push in one command
gh repo create jetson-fabric-detection --public --source=. --remote=origin --push
```

---

## Troubleshooting

### Authentication Issues

If you get authentication errors:

1. **Use Personal Access Token (HTTPS):**
   - Go to GitHub → Settings → Developer settings → Personal access tokens
   - Generate a new token with `repo` permissions
   - Use token as password when pushing

2. **Use SSH Keys (Recommended):**
   ```bash
   # Generate SSH key (if you don't have one)
   ssh-keygen -t ed25519 -C "your_email@example.com"
   
   # Add to SSH agent
   eval "$(ssh-agent -s)"
   ssh-add ~/.ssh/id_ed25519
   
   # Copy public key and add to GitHub
   cat ~/.ssh/id_ed25519.pub
   # Then add this to GitHub → Settings → SSH and GPG keys
   ```

### Change Remote URL

If you need to change the remote URL:

```bash
# View current remote
git remote -v

# Change remote URL
git remote set-url origin https://github.com/YOUR_USERNAME/jetson-fabric-detection.git
```

### Force Push (if needed)

⚠️ **Only use if you know what you're doing:**

```bash
git push -u origin main --force
```

---

## Next Steps After Pushing

1. **Add Topics/Tags** on GitHub repository page for better discoverability:
   - `jetson-nano`
   - `yolov8`
   - `tensorrt`
   - `fabric-detection`
   - `computer-vision`
   - `edge-ai`

2. **Add a License** (if you want):
   - Go to repository → Add file → Create new file
   - Name it `LICENSE`
   - Choose a license template (MIT, Apache 2.0, etc.)

3. **Enable GitHub Pages** (optional):
   - Settings → Pages
   - Source: `main` branch → `/docs` folder

---

## Quick Reference

```bash
# Check status
git status

# View commits
git log --oneline

# View remote
git remote -v

# Push updates (after making changes)
git add .
git commit -m "Your commit message"
git push
```

---

**Your code is ready to push! 🎉**

