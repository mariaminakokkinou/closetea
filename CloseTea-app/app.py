from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import random

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets" / "placeholders"
CATEGORIES = ["Tops", "Bottoms", "Dresses", "Outerwear", "Shoes", "Accessories"]
OCCASIONS = ["Everyday", "First date", "Work", "Party", "Weekend"]
SEASONS = ["Spring", "Summer", "Autumn", "Winter"]
STYLES = ["Minimal", "Streetwear", "Classic", "Romantic", "Colorful"]
COLORS = ["Rose", "Cream", "Navy", "Sage", "Black", "Denim", "Red", "Lilac"]
BRAND_NAMES = [
    "Morrow Studio", "Soft Current", "Blue Finch", "Daylight Goods",
    "Sunday Archive", "Little Orbit", "North Thread", "Velvet April",
    "Common Ground", "Juniper House", "Form & Field", "Cloud Nine",
]
CAT_FEATURES = ["style", "preferred_occasion", "occasion", "season", "category_mix"]
NUM_FEATURES = [
    "occasion_fit", "season_fit", "sponsored", "item_count", "item_fit",
]
TABLES = [
    "users", "brands", "clothing_items", "concepts", "outfits", "outfit_items",
    "interactions", "comments", "follows",
]


def _placeholders() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    paths = {
        "tops": "M35 28 50 20 63 28 78 42 68 53 62 47 62 88 38 88 38 47 32 53 22 42Z",
        "bottoms": "M35 20h30l-3 68H48l-3-39-3 39H28Z",
        "dresses": "M43 20h14l5 20 15 48H23l15-48Z",
        "outerwear": "M39 20 50 27 61 20 74 34 67 47 62 42v46H38V42l-5 5-7-13Z",
        "shoes": "M25 58c13 0 18-12 20-25h10l7 19 16 9c7 4 7 15-2 17H27c-12 0-13-17-2-20Z",
        "accessories": "M50 26a25 25 0 1 0 0 50 25 25 0 1 0 0-50",
    }
    tints = ["#db9b85", "#647b9d", "#b97891", "#778c74", "#c39255", "#b59acb"]
    for (category, shape), tint in zip(paths.items(), tints):
        (ASSETS / f"{category}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
            f'<rect width="100" height="100" rx="24" fill="#f7eee7"/>'
            f'<path d="{shape}" fill="{tint}" stroke="#493d39" stroke-width="2" '
            f'stroke-linejoin="round"/></svg>',
            encoding="utf-8",
        )


def _seed() -> None:
    DATA.mkdir(exist_ok=True)
    if all((DATA / f"{table}.csv").exists() for table in TABLES):
        return
    rng, py = np.random.default_rng(20261228), random.Random(20261228)
    now = datetime.now(timezone.utc)
    first = ["Avery", "Riley", "Jordan", "Casey", "Morgan", "Quinn", "Taylor",
             "Rowan", "Jamie", "Sage", "Cameron", "Dakota", "Emery", "Finley"]
    last = ["Bennett", "Rivera", "Hayes", "Kim", "Patel", "Brooks", "Nguyen",
            "Ellis", "Chen", "Reed", "Cruz", "Wells", "Park", "Lane"]
    uids = [f"u{i:03d}" for i in range(200)]
    users = pd.DataFrame({
        "user_id": uids,
        "name": [f"{py.choice(first)} {py.choice(last)}" for _ in uids],
        "username": [f"closetfriend{i:03d}" for i in range(200)],
        "style": rng.choice(STYLES, 200),
        "preferred_occasion": rng.choice(OCCASIONS, 200),
        "public": rng.random(200) < 0.72,
        "points": rng.integers(20, 420, 200),
        "bio": rng.choice([
            "Getting dressed is my favorite little ritual.",
            "Thrift finds, good coffee, repeat.",
            "Building outfits from what I already own.",
            "Here for color, layers, and inspiration.",
        ], 200),
    })
    brands = pd.DataFrame({
        "brand_id": [f"b{i:02d}" for i in range(len(BRAND_NAMES))],
        "name": BRAND_NAMES,
    })
    item_rows = []
    for i in range(3000):
        category = py.choice(CATEGORIES)
        brand = int(rng.integers(0, len(BRAND_NAMES) + 1))
        item_rows.append({
            "item_id": f"i{i:04d}", "owner_id": py.choice(uids),
            "name": f"{py.choice(['Easy', 'Favorite', 'Vintage', 'Everyday', 'Soft'])} {category.lower()}",
            "category": category, "color": py.choice(COLORS),
            "season": py.choice(SEASONS), "occasion": py.choice(OCCASIONS),
            "image_path": f"assets/placeholders/{category.lower()}.svg",
            "brand_id": f"b{brand:02d}" if brand < len(BRAND_NAMES) else "",
            "sponsored": bool(rng.random() < 0.075),
        })
    items = pd.DataFrame(item_rows)
    user_items = {uid: group.item_id.tolist() for uid, group in items.groupby("owner_id")}
    concepts = pd.DataFrame([{
        "concept_id": f"c{i:04d}", "author_id": py.choice(uids),
        "prompt": py.choice([
            "Help me style a first date look", "An outfit for a big presentation",
            "Something fun for Saturday night", "A cozy look for a rainy day",
            "What would you wear to an art opening?", "A low-key weekend outfit",
            "One piece, three ways", "Help me find a fresh work look",
        ]),
        "occasion": py.choice(OCCASIONS), "season": py.choice(SEASONS),
        "created_at": (now - timedelta(hours=py.randint(1, 24 * 14))).isoformat(),
        "reply_deadline": (now - timedelta(hours=py.randint(1, 24 * 14))).isoformat(),
        "ai_reply": "", "ai_replied_at": "",
    } for i in range(420)])
    concept_by_id = concepts.set_index("concept_id")
    outfit_rows, outfit_item_rows = [], []
    for i in range(1500):
        owner = py.choice(uids)
        wardrobe = user_items.get(owner, [])
        if len(wardrobe) < 2:
            continue
        chosen = py.sample(wardrobe, min(py.randint(2, 4), len(wardrobe)))
        cid = f"c{py.randrange(len(concepts)):04d}"
        concept = concept_by_id.loc[cid]
        oid = f"o{i:04d}"
        outfit_rows.append({
            "outfit_id": oid, "creator_id": owner, "concept_id": cid,
            "title": py.choice(["A little dressed up", "Soft layers", "The one that works",
                                "Color after dark", "A good day uniform", "Weekend favorite"]),
            "occasion": concept.occasion, "season": concept.season,
            "created_at": (now - timedelta(hours=py.randint(1, 24 * 45))).isoformat(),
            "item_count": len(chosen),
        })
        outfit_item_rows.extend({"outfit_id": oid, "item_id": iid} for iid in chosen)
    outfits = pd.DataFrame(outfit_rows)
    outfit_items = pd.DataFrame(outfit_item_rows)
    item_lookup = items.set_index("item_id")
    cat_mix, sponsored = {}, {}
    for oid, group in outfit_items.groupby("outfit_id"):
        selected = item_lookup.loc[group.item_id]
        cat_mix[oid] = "/".join(sorted(set(selected.category)))
        sponsored[oid] = bool(selected.sponsored.any())
    outfits["category_mix"] = outfits.outfit_id.map(cat_mix)
    outfits["sponsored"] = outfits.outfit_id.map(sponsored)
    user_lookup = users.set_index("user_id")
    impression_rows = []
    outfit_lookup = outfits.set_index("outfit_id")
    for i in range(20000):
        uid, oid = py.choice(uids), f"o{py.randrange(1500):04d}"
        if oid not in outfit_lookup.index:
            continue
        u, o = user_lookup.loc[uid], outfit_lookup.loc[oid]
        score = -2.15 + (0.85 if u.preferred_occasion == o.occasion else 0)
        score += 0.3 if o.season in ["Spring", "Autumn"] else 0
        score += 0.25 if u.style in ["Romantic", "Colorful"] and o.occasion in ["First date", "Party"] else 0
        probability = 1 / (1 + np.exp(-(score + rng.normal(0, 0.85))))
        impression_rows.append({
            "interaction_id": f"x{i:05d}", "user_id": uid, "outfit_id": oid,
            "event_type": "like" if rng.random() < probability else "view",
            "timestamp": (now - timedelta(hours=py.randint(0, 24 * 40))).isoformat(),
        })
    interactions = pd.DataFrame(impression_rows)
    comments = pd.DataFrame([{
        "comment_id": f"m{i:04d}", "outfit_id": f"o{py.randrange(1500):04d}",
        "user_id": py.choice(uids),
        "text": py.choice([
            "Love how this all comes together!", "That color is so good.",
            "Stealing this layering idea.", "Such a good look ✨",
            "Where did you find those shoes?",
        ]),
        "created_at": (now - timedelta(hours=py.randint(0, 24 * 20))).isoformat(),
    } for i in range(360)])
    follows = pd.DataFrame([{
        "follower_id": py.choice(uids), "followed_id": py.choice(uids),
        "status": py.choice(["pending", "approved"]),
    } for _ in range(260)]).drop_duplicates(["follower_id", "followed_id"])
    for name, frame in {
        "users": users, "brands": brands, "clothing_items": items,
        "concepts": concepts, "outfits": outfits, "outfit_items": outfit_items,
        "interactions": interactions, "comments": comments, "follows": follows,
    }.items():
        frame.to_csv(DATA / f"{name}.csv", index=False)


def load_data() -> dict[str, pd.DataFrame]:
    _seed()
    _placeholders()
    return {name: pd.read_csv(DATA / f"{name}.csv", keep_default_na=False) for name in TABLES}


def current_season() -> str:
    month = datetime.now().month
    return "Winter" if month in (12, 1, 2) else "Spring" if month in (3, 4, 5) else "Summer" if month in (6, 7, 8) else "Autumn"


def save(data: dict[str, pd.DataFrame], table: str) -> None:
    data[table].to_csv(DATA / f"{table}.csv", index=False)


def accessible_users(data: dict[str, pd.DataFrame], uid: str) -> set[str]:
    public_ids = set(data["users"].loc[
        data["users"].public.astype(str).str.lower().eq("true"), "user_id"
    ])
    approved_ids = set(data["follows"].loc[
        data["follows"].follower_id.eq(uid) & data["follows"].status.eq("approved"),
        "followed_id",
    ])
    return public_ids | approved_ids | {uid}


def outfit_details(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    result = data["outfits"].copy()
    item_lookup = data["clothing_items"].set_index("item_id")
    outfits_by_id = result.set_index("outfit_id")
    mixes, sponsored, item_fit = {}, {}, {}
    for oid, group in data["outfit_items"].groupby("outfit_id"):
        ids = [iid for iid in group.item_id if iid in item_lookup.index]
        selected = item_lookup.loc[ids]
        mixes[oid] = "/".join(sorted(set(selected.category)))
        sponsored[oid] = int(selected.sponsored.astype(str).str.lower().eq("true").any())
        outfit = outfits_by_id.loc[oid]
        item_fit[oid] = float(
            ((selected.season == outfit.season) & (selected.occasion == outfit.occasion)).mean()
        )
    result["category_mix"] = result.outfit_id.map(mixes).fillna("Unknown")
    result["sponsored"] = result.outfit_id.map(sponsored).fillna(0).astype(int)
    result["item_fit"] = result.outfit_id.map(item_fit).fillna(0.0)
    result["item_count"] = pd.to_numeric(result.item_count, errors="coerce").fillna(1)
    return result


@st.cache_resource
def train_model() -> tuple[Pipeline | None, dict[str, float]]:
    data = load_data()
    users = data["users"].set_index("user_id")
    outfits = outfit_details(data).set_index("outfit_id")
    frame = data["interactions"].copy()
    frame["label"] = frame.event_type.eq("like").astype(int)
    frame["style"] = frame.user_id.map(users["style"])
    frame["preferred_occasion"] = frame.user_id.map(users["preferred_occasion"])
    for column in ["occasion", "season", "category_mix", "sponsored", "item_count", "item_fit"]:
        frame[column] = frame.outfit_id.map(outfits[column])
    frame["occasion_fit"] = (frame.preferred_occasion == frame.occasion).astype(int)
    frame["season_fit"] = (frame.season == current_season()).astype(int)
    frame = frame.dropna(subset=CAT_FEATURES + NUM_FEATURES + ["label"])
    if len(frame) < 50 or frame.label.nunique() < 2:
        return None, {}
    train, test = train_test_split(frame, test_size=0.2, random_state=41, stratify=frame.label)
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("numeric", StandardScaler(), NUM_FEATURES),
    ])
    model = Pipeline([
        ("features", prep),
        ("classifier", LogisticRegression(max_iter=500, class_weight="balanced")),
    ])
    model.fit(train[CAT_FEATURES + NUM_FEATURES], train.label)
    model_scores = model.predict_proba(test[CAT_FEATURES + NUM_FEATURES])[:, 1]
    popularity = train.groupby("outfit_id").label.mean()
    scored = test[["user_id", "outfit_id", "label"]].copy()
    scored["popularity"] = scored.outfit_id.map(popularity).fillna(train.label.mean())
    scored["model_score"] = model_scores
    precisions = {"model": [], "popularity": []}
    for _, group in scored.groupby("user_id"):
        if len(group) >= 5:
            for method in precisions:
                precisions[method].append(
                    float(group.nlargest(5, f"{method}_score" if method == "model" else method).label.mean())
                )
    return model, {
        "model_auc": float(roc_auc_score(test.label, model_scores)),
        "popularity_auc": float(roc_auc_score(test.label, scored.popularity)),
        "model_precision_at_5": float(np.mean(precisions["model"])) if precisions["model"] else 0.0,
        "popularity_precision_at_5": float(np.mean(precisions["popularity"])) if precisions["popularity"] else 0.0,
        "train_rows": int(len(train)),
    }


def recommend(data: dict[str, pd.DataFrame], uid: str, occasion: str, season: str) -> pd.DataFrame:
    model, _ = train_model()
    details = outfit_details(data)
    details = details[details.creator_id.isin(accessible_users(data, uid))]
    candidates = details[
        details.occasion.eq(occasion)
        & details.season.eq(season)
        & details.item_fit.gt(0)
    ].copy()
    if candidates.empty:
        return candidates
    user = data["users"].set_index("user_id").loc[uid]
    candidates["style"] = user.style
    candidates["preferred_occasion"] = user.preferred_occasion
    candidates["occasion_fit"] = int(occasion == user.preferred_occasion)
    candidates["season_fit"] = int(season == current_season())
    candidates["like_probability"] = (
        model.predict_proba(candidates[CAT_FEATURES + NUM_FEATURES])[:, 1]
        if model else 0.5
    )
    return candidates.sort_values("like_probability", ascending=False)


def auto_reply(data: dict[str, pd.DataFrame]) -> bool:
    concepts = data["concepts"]
    now = datetime.now(timezone.utc)
    changed = False
    for idx, concept in concepts.iterrows():
        if concept.ai_reply or data["outfits"].concept_id.eq(concept.concept_id).any():
            continue
        try:
            deadline = pd.Timestamp(concept.reply_deadline)
        except (TypeError, ValueError):
            continue
        if deadline.tzinfo is None:
            deadline = deadline.tz_localize("UTC")
        if deadline.to_pydatetime() > now:
            continue
        concepts.at[idx, "ai_reply"] = (
            f"Stylist idea: try a {concept.season.lower()} look for {concept.occasion.lower()} "
            "with one standout color and a relaxed layer. Start with pieces you already own."
        )
        concepts.at[idx, "ai_replied_at"] = now.isoformat()
        changed = True
    if changed:
        save(data, "concepts")
    return changed


@st.fragment(run_every="30s")
def stylist_watch() -> None:
    data = load_data()
    if auto_reply(data):
        st.rerun()
    st.caption("✦ Stylist checks unanswered concepts automatically.")


def points(data: dict[str, pd.DataFrame], uid: str, value: int) -> None:
    mask = data["users"].user_id.eq(uid)
    current = pd.to_numeric(data["users"].loc[mask, "points"], errors="coerce").fillna(0)
    data["users"].loc[mask, "points"] = current + value
    save(data, "users")


def outfit_card(data: dict[str, pd.DataFrame], outfit: pd.Series, uid: str) -> None:
    oid = str(outfit.outfit_id)
    links = data["outfit_items"]
    ids = links.loc[links.outfit_id.eq(oid), "item_id"].tolist()
    items = data["clothing_items"]
    pieces = items[items.item_id.isin(ids)]
    events = data["interactions"]
    liked = ((events.outfit_id.eq(oid)) & (events.user_id.eq(uid)) &
             events.event_type.eq("like")).any()
    likes = int(((events.outfit_id.eq(oid)) & events.event_type.eq("like")).sum())
    with st.container(border=True):
        image_col, body = st.columns([1, 2.5])
        with image_col:
            if not pieces.empty:
                path = ROOT / pieces.iloc[0].image_path
                if path.exists():
                    st.image(str(path), width="stretch")
        with body:
            st.markdown(f"**{outfit.title}**")
            creator = data["users"].loc[data["users"].user_id.eq(outfit.creator_id)]
            username = creator.iloc[0]["username"] if not creator.empty else "closetfriend"
            st.caption(f"@{username} · {outfit.occasion} · {outfit.season}")
            sponsored = pieces.sponsored.astype(str).str.lower().eq("true")
            if sponsored.any():
                brand_ids = pieces.loc[sponsored, "brand_id"].tolist()
                brand_names = data["brands"].loc[data["brands"].brand_id.isin(brand_ids), "name"]
                brand = brand_names.iloc[0] if not brand_names.empty else "Featured brand"
                st.markdown(f"🏷️ **{brand}** · Paid partnership")
            st.write("Pieces: " + ", ".join(pieces.name.tolist()))
            like_col, _ = st.columns([1, 2])
            with like_col:
                if st.button(f"{'♥' if liked else '♡'} {likes}", key=f"like-{oid}"):
                    if liked:
                        remove = (events.outfit_id.eq(oid) & events.user_id.eq(uid) & events.event_type.eq("like"))
                        data["interactions"] = events.loc[~remove]
                    else:
                        data["interactions"] = pd.concat([events, pd.DataFrame([{
                            "interaction_id": f"live-{int(datetime.now().timestamp() * 1000)}",
                            "user_id": uid, "outfit_id": oid, "event_type": "like",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }])], ignore_index=True)
                        points(data, uid, 2)
                    save(data, "interactions")
                    st.rerun()
            with st.expander("Comments"):
                comments = data["comments"].loc[data["comments"].outfit_id.eq(oid)]
                for _, comment in comments.tail(4).iterrows():
                    st.markdown(f"**@{comment.user_id}** {comment.text}")
                with st.form(f"comment-{oid}", clear_on_submit=True):
                    text = st.text_input("Add a kind comment")
                    if st.form_submit_button("Post comment") and text.strip():
                        data["comments"] = pd.concat([data["comments"], pd.DataFrame([{
                            "comment_id": f"live-{int(datetime.now().timestamp() * 1000)}",
                            "outfit_id": oid, "user_id": uid, "text": text.strip(),
                            "created_at": datetime.now(timezone.utc).isoformat(),
                        }])], ignore_index=True)
                        save(data, "comments")
                        points(data, uid, 3)
                        st.rerun()


def page_feed(data: dict[str, pd.DataFrame], uid: str) -> None:
    st.subheader("The feed")
    st.caption("Outfit ideas from your community, made from real wardrobes.")
    with st.expander("Share an outfit idea"):
        with st.form("new-concept", clear_on_submit=True):
            prompt = st.text_input("What would you like outfit ideas for?")
            left, right = st.columns(2)
            occasion = left.selectbox("Occasion", OCCASIONS)
            season = right.selectbox("Season", SEASONS, index=SEASONS.index(current_season()))
            timeout = st.number_input("Stylist reply after (minutes)", min_value=1, max_value=1440, value=30)
            submitted = st.form_submit_button("Post concept")
        if submitted:
            if not prompt.strip():
                st.error("Add a short concept first.")
            else:
                now = datetime.now(timezone.utc)
                cid = f"live-c{int(now.timestamp() * 1000)}"
                data["concepts"] = pd.concat([data["concepts"], pd.DataFrame([{
                    "concept_id": cid, "author_id": uid, "prompt": prompt.strip(),
                    "occasion": occasion, "season": season,
                    "created_at": now.isoformat(),
                    "reply_deadline": (now + timedelta(minutes=int(timeout))).isoformat(),
                    "ai_reply": "", "ai_replied_at": "",
                }])], ignore_index=True)
                save(data, "concepts")
                st.success("Concept shared with the community.")
                st.rerun()
    concepts = data["concepts"].sort_values("created_at", ascending=False).head(4)
    with st.container(border=True):
        st.markdown("**Looking for an idea?**")
        cols = st.columns(2)
        for i, (_, concept) in enumerate(concepts.iterrows()):
            with cols[i % 2]:
                st.markdown("💭 " + concept.prompt)
                if concept.ai_reply:
                    st.caption("✦ Stylist: " + concept.ai_reply)
                elif data["outfits"].concept_id.eq(concept.concept_id).any():
                    st.caption("Community is on it ✨")
                else:
                    st.caption(f"{concept.occasion} · {concept.season}")
    occasion = st.selectbox("Browse by occasion", ["All occasions"] + OCCASIONS)
    visible = accessible_users(data, uid)
    outfits = data["outfits"].loc[data["outfits"].creator_id.isin(visible)]
    outfits = outfits.sort_values("created_at", ascending=False)
    if occasion != "All occasions":
        outfits = outfits[outfits.occasion.eq(occasion)]
    for _, outfit in outfits.head(15).iterrows():
        outfit_card(data, outfit, uid)


def page_wardrobe(data: dict[str, pd.DataFrame], uid: str) -> None:
    st.subheader("Wardrobe & profile")
    users, follows = data["users"], data["follows"]
    owner = st.selectbox(
        "Explore a closet", users.user_id.tolist(),
        format_func=lambda x: "Your closet" if x == uid else "@" + users.loc[users.user_id.eq(x), "username"].iloc[0],
    )
    if owner == uid:
        profile = users.loc[users.user_id.eq(uid)].iloc[0]
        public = str(profile.public).lower() == "true"
        value = st.toggle("Public wardrobe", value=public)
        if value != public:
            users.loc[users.user_id.eq(uid), "public"] = value
            save(data, "users")
        st.markdown(f"### {profile['name']} · @{profile.username}")
        st.caption(profile.bio)
        with st.expander("Add a clothing piece"):
            with st.form("add-clothing-item", clear_on_submit=True):
                item_name = st.text_input("Piece name")
                left, right = st.columns(2)
                category = left.selectbox("Category", CATEGORIES, key="new-item-category")
                color = right.selectbox("Color", COLORS)
                season = left.selectbox("Season", SEASONS, key="new-item-season")
                occasion = right.selectbox("Best for", OCCASIONS)
                upload = st.file_uploader("Photo (optional)", type=["png", "jpg", "jpeg", "webp"])
                add_item = st.form_submit_button("Add to wardrobe")
            if add_item:
                if not item_name.strip():
                    st.error("Give the clothing piece a name.")
                else:
                    item_id = f"live-i{int(datetime.now().timestamp() * 1000)}"
                    image_path = f"assets/placeholders/{category.lower()}.svg"
                    if upload is not None:
                        upload_dir = ASSETS / "uploads"
                        upload_dir.mkdir(parents=True, exist_ok=True)
                        filename = f"{item_id}{Path(upload.name).suffix.lower()}"
                        (upload_dir / filename).write_bytes(upload.getvalue())
                        image_path = f"assets/placeholders/uploads/{filename}"
                    data["clothing_items"] = pd.concat([data["clothing_items"], pd.DataFrame([{
                        "item_id": item_id, "owner_id": uid, "name": item_name.strip(),
                        "category": category, "color": color, "season": season,
                        "occasion": occasion, "image_path": image_path,
                        "brand_id": "", "sponsored": False,
                    }])], ignore_index=True)
                    save(data, "clothing_items")
                    points(data, uid, 5)
                    st.success("Piece added! +5 points")
                    st.rerun()
        pending = follows.index[follows.followed_id.eq(uid) & follows.status.eq("pending")].tolist()
        if pending:
            st.markdown("**Follow requests**")
            for idx in pending:
                requester = follows.at[idx, "follower_id"]
                username = users.loc[users.user_id.eq(requester), "username"].iloc[0]
                left, right = st.columns([3, 1])
                left.write(f"@{username} wants to follow your wardrobe")
                if right.button("Approve", key=f"approve-{idx}"):
                    follows.at[idx, "status"] = "approved"
                    save(data, "follows")
                    st.rerun()
    else:
        public = str(users.loc[users.user_id.eq(owner), "public"].iloc[0]).lower() == "true"
        approved = ((follows.follower_id.eq(uid) & follows.followed_id.eq(owner) &
                     follows.status.eq("approved")).any())
        pending = ((follows.follower_id.eq(uid) & follows.followed_id.eq(owner) &
                    follows.status.eq("pending")).any())
        if not public and not approved:
            if pending:
                st.info("Follow request pending.")
            elif st.button("Request to follow"):
                data["follows"] = pd.concat([follows, pd.DataFrame([{
                    "follower_id": uid, "followed_id": owner, "status": "pending",
                }])], ignore_index=True)
                save(data, "follows")
                st.success("Request sent.")
            st.info("This wardrobe is private.")
            return
        profile = users.loc[users.user_id.eq(owner)].iloc[0]
        st.markdown(f"### {profile['name']} · @{profile.username}")
        st.caption(profile.bio)
    closet = data["clothing_items"].loc[data["clothing_items"].owner_id.eq(owner)]
    st.markdown(f"**{len(closet)} pieces**")
    category = st.selectbox("Category", ["All"] + CATEGORIES)
    if category != "All":
        closet = closet[closet.category.eq(category)]
    cols = st.columns(3)
    for i, (_, item) in enumerate(closet.head(30).iterrows()):
        with cols[i % 3]:
            path = ROOT / item.image_path
            if path.exists():
                st.image(str(path), width="stretch")
            st.markdown(f"**{item['name']}**")
            st.caption(f"{item.category} · {item.color} · {item.season}")


def page_builder(data: dict[str, pd.DataFrame], uid: str) -> None:
    st.subheader("Outfit builder")
    st.caption("Make a look from your closet or one you can access.")
    users = data["users"]
    approved = data["follows"].loc[
        data["follows"].follower_id.eq(uid) & data["follows"].status.eq("approved"), "followed_id"
    ].tolist()
    public = users.loc[users.public.astype(str).str.lower().eq("true"), "user_id"].tolist()
    accessible = list(dict.fromkeys([uid] + public + approved))
    owner = st.selectbox(
        "Choose a wardrobe", accessible,
        format_func=lambda x: "My wardrobe" if x == uid else "@" + users.loc[users.user_id.eq(x), "username"].iloc[0],
    )
    concepts = data["concepts"]
    cid = st.selectbox(
        "Concept", concepts.concept_id.tolist(),
        format_func=lambda x: concepts.loc[concepts.concept_id.eq(x), "prompt"].iloc[0],
    )
    concept = concepts.loc[concepts.concept_id.eq(cid)].iloc[0]
    closet = data["clothing_items"].loc[data["clothing_items"].owner_id.eq(owner)]
    selections = {}
    with st.form("builder"):
        title = st.text_input("Outfit name", "A look for today")
        for category in CATEGORIES:
            items = closet[closet.category.eq(category)]
            if not items.empty:
                selections[category] = st.multiselect(
                    category, items.item_id.tolist(),
                    format_func=lambda iid: closet.loc[closet.item_id.eq(iid), "name"].iloc[0],
                )
        publish = st.form_submit_button("Publish outfit")
    selected = [iid for group in selections.values() for iid in group]
    if publish:
        if len(selected) < 2:
            st.error("Choose at least two pieces.")
            return
        oid = f"live-{int(datetime.now().timestamp() * 1000)}"
        data["outfits"] = pd.concat([data["outfits"], pd.DataFrame([{
            "outfit_id": oid, "creator_id": uid, "concept_id": cid,
            "title": title.strip() or "A look for today", "occasion": concept.occasion,
            "season": concept.season, "created_at": datetime.now(timezone.utc).isoformat(),
            "item_count": len(selected),
        }])], ignore_index=True)
        data["outfit_items"] = pd.concat([data["outfit_items"], pd.DataFrame([
            {"outfit_id": oid, "item_id": iid} for iid in selected
        ])], ignore_index=True)
        save(data, "outfits")
        save(data, "outfit_items")
        points(data, uid, 10)
        st.success("Outfit published! +10 points")
        st.rerun()


def page_stylist(data: dict[str, pd.DataFrame], uid: str) -> None:
    st.subheader("Your AI stylist")
    st.caption("Locally trained recommendations—no paid AI API.")
    with st.expander("How recommendations work"):
        st.write("The stylist filters by occasion and season, then ranks community looks by predicted like probability. The model learns from outfit impressions, likes, and style preferences.")
    a, b = st.columns(2)
    occasion = a.selectbox("Occasion", OCCASIONS, index=1)
    season = b.selectbox("Season", SEASONS, index=SEASONS.index(current_season()))
    results = recommend(data, uid, occasion, season)
    if results.empty:
        st.info("No looks match these filters yet. Try another occasion or season.")
    else:
        st.markdown(f"**{len(results)} matching looks · ranked for you**")
        user = data["users"].set_index("user_id").loc[uid]
        for _, result in results.head(6).iterrows():
            outfit = data["outfits"].loc[data["outfits"].outfit_id.eq(result.outfit_id)].iloc[0]
            pieces = data["clothing_items"].loc[
                data["clothing_items"].item_id.isin(
                    data["outfit_items"].loc[data["outfit_items"].outfit_id.eq(result.outfit_id), "item_id"]
                )
            ]
            reasons = [f"fits your {occasion.lower()} plan"]
            reasons.append("includes pieces tagged for this season and occasion")
            if user.preferred_occasion == occasion:
                reasons.append("matches your preferred occasion")
            if season == current_season():
                reasons.append(f"right for {season.lower()}")
            if pieces.color.nunique() > 1:
                reasons.append("balances a mix of colors")
            st.markdown(f"### {result.like_probability:.0%} predicted like")
            st.caption("Why this look: " + " · ".join(reasons))
            outfit_card(data, outfit, uid)
    _, metrics = train_model()
    if metrics:
        st.markdown("### Model check · held-out test set")
        st.caption("Popularity baseline ranks outfits by training-set like rate.")
        x, y, z, w = st.columns(4)
        x.metric("Model AUC", f"{metrics['model_auc']:.3f}")
        y.metric("Popularity AUC", f"{metrics['popularity_auc']:.3f}")
        z.metric("Model Precision@5", f"{metrics['model_precision_at_5']:.1%}")
        w.metric("Popularity Precision@5", f"{metrics['popularity_precision_at_5']:.1%}")


def page_analytics(data: dict[str, pd.DataFrame]) -> None:
    st.subheader("Closet community insights")
    events = data["interactions"]
    likes = events[events.event_type.eq("like")].groupby("outfit_id").size()
    outfits = data["outfits"].copy()
    outfits["likes"] = outfits.outfit_id.map(likes).fillna(0).astype(int)
    usage = data["outfit_items"].groupby("item_id").size()
    items = data["clothing_items"].copy()
    items["uses"] = items.item_id.map(usage).fillna(0).astype(int)
    a, b, c = st.columns(3)
    a.metric("Outfit likes", f"{len(events[events.event_type.eq('like')]):,}")
    b.metric("Outfit views", f"{len(events[events.event_type.eq('view')]):,}")
    c.metric("Closet pieces", f"{len(items):,}")
    left, right = st.columns(2)
    with left:
        st.markdown("### Most-loved outfits")
        st.bar_chart(outfits.nlargest(8, "likes").set_index("title")[["likes"]])
    with right:
        st.markdown("### Most-used pieces")
        st.bar_chart(items.nlargest(8, "uses").set_index("name")[["uses"]])
    never = items[items.uses.eq(0)]
    st.markdown(f"### Never worn in a community outfit · {len(never):,}")
    st.dataframe(never[["name", "category", "color", "season"]].head(12), hide_index=True, width="stretch")
    st.markdown("### Sponsored item performance")
    sponsored = items[items.sponsored.astype(str).str.lower().eq("true")]
    outfit_ids = set(data["outfit_items"].loc[data["outfit_items"].item_id.isin(sponsored.item_id), "outfit_id"])
    result = outfits[outfits.outfit_id.isin(outfit_ids)]
    if result.empty:
        st.info("No sponsored looks have been published yet.")
    else:
        report = result.groupby("occasion").agg(outfits=("outfit_id", "count"), likes=("likes", "sum"))
        report["likes per outfit"] = (report.likes / report.outfits).round(1)
        st.dataframe(report, width="stretch")


def page_leaderboard(data: dict[str, pd.DataFrame]) -> None:
    st.subheader("Kindness looks good on you")
    st.caption("Share outfits, leave thoughtful comments, and cheer on the community.")
    users = data["users"].copy()
    users["points"] = pd.to_numeric(users.points, errors="coerce").fillna(0)
    users = users.nlargest(20, "points").reset_index(drop=True)
    users["rank"] = np.arange(1, len(users) + 1)
    users["badge"] = users.points.apply(
        lambda n: "✨ Style icon" if n >= 350 else "💫 Outfit maker" if n >= 180 else "🌱 Rising stylist"
    )
    st.dataframe(users[["rank", "username", "points", "badge"]].rename(
        columns={"username": "closet friend", "points": "kindness points"}
    ), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="CloseTea", page_icon="🧥", layout="wide")
    st.markdown("""
    <style>
      .stApp {background:#fbf8f3;color:#302b28}
      h1,h2,h3 {font-family:Georgia,serif;color:#302b28}
      [data-testid="stSidebar"] {background:#f1e8df}
      .stButton button {border-radius:999px;border-color:#d4b8a6}
      div[data-testid="stMetric"] {background:white;border:1px solid #eee2d8;padding:14px;border-radius:14px}
    </style>
    """, unsafe_allow_html=True)
    data = load_data()
    st.sidebar.markdown("# 🧥 CloseTea")
    st.sidebar.caption("Your wardrobe, in good company.")
    user_ids = data["users"].user_id.tolist()
    if "current_user" not in st.session_state:
        st.session_state.current_user = user_ids[0]
    uid = st.sidebar.selectbox(
        "You're visiting as", user_ids, key="current_user",
        format_func=lambda x: "@" + data["users"].loc[data["users"].user_id.eq(x), "username"].iloc[0],
    )
    page = st.sidebar.radio("Explore", [
        "Feed", "Wardrobe", "Outfit builder", "AI stylist", "Analytics", "Leaderboard",
    ])
    stylist_watch()
    score = data["users"].loc[data["users"].user_id.eq(uid), "points"].iloc[0]
    st.sidebar.markdown(f"✨ **{score} points**")
    st.sidebar.caption("Fictional community · local CSV storage")
    st.markdown("# CloseTea")
    st.markdown("### Get dressed. Get inspired. Pass it on.")
    if page == "Feed":
        page_feed(data, uid)
    elif page == "Wardrobe":
        page_wardrobe(data, uid)
    elif page == "Outfit builder":
        page_builder(data, uid)
    elif page == "AI stylist":
        page_stylist(data, uid)
    elif page == "Analytics":
        page_analytics(data)
    else:
        page_leaderboard(data)


if __name__ == "__main__":
    main()
