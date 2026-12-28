# CloseTea

A browser-based social wardrobe prototype built with Streamlit, pandas, and a local
scikit-learn model. It uses fictional people and brands and makes no paid API calls.

## Run

```bash
cd /workspaces/codespaces-blank/CloseTea-app
python -m pip install -r requirements.txt
streamlit run app.py
```

On first launch the app creates a repeatable synthetic community (200 users, 3,000
clothing items, 1,500 outfits, and about 20,000 outfit impressions) in `data/`,
plus local clothing SVG placeholders. CSVs persist between launches, so prototype
activity is retained. To reset, remove the generated CSV files under `data/`.

## Pages

- **Feed:** explore concepts and outfits, like looks, and comment.
- **Wardrobe:** upload clothing photos, browse closets, change public/private
  visibility, request to follow, and approve private-wardrobe follow requests.
- **Outfit builder:** publish a concept-led look from an accessible wardrobe.
- **AI stylist:** filter by occasion and season, rank looks by predicted like
  probability using matching item tags, see an explanation, and compare test-set
  AUC and Precision@5 with a popularity baseline.
- **Analytics:** review likes, item use, never-worn pieces, and sponsored performance.
- **Leaderboard:** view points and badges.

Unanswered concepts receive a short stylist reply after their configured deadline;
the open app checks deadlines every 30 seconds.
