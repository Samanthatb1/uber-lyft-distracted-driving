# Reddit Distracted Driving Research

Prototype research utility for estimating how often Reddit posts complain about `Uber` and `Lyft` drivers being distracted while driving.

This project pulls recent Reddit submissions about `Uber` and `Lyft`, then uses a lightweight `sentence-transformers` model plus keyword checks to estimate which posts are complaints about distracted driving.

It is designed for:
- low setup cost,
- low or zero model cost,
- and easy manual review of the results.

## Status

This is an early prototype intended for research workflow setup and API access. The repository is structured and runnable, but the search queries and classification thresholds should still be tuned before relying on the counts.

## What It Does

1. Uses Reddit's official OAuth API to search submissions in target subreddits.
2. Pulls posts matching Uber/Lyft distracted-driving query variants.
3. De-duplicates posts by Reddit submission ID.
4. Classifies each post as `positive`, `maybe`, or `negative`.
5. Writes:
   - `output/raw_posts.csv`
   - `output/classified_posts.csv`
   - `output/report.md`

## Reddit API Setup

You only need a Reddit app `client id` and `client secret`. This project uses application-only OAuth, so it does not require your Reddit password.

### 1. Create a Reddit app

Go to:

- [https://www.reddit.com/prefs/apps](https://www.reddit.com/prefs/apps)

Then:

1. Sign in to your Reddit account.
2. Click `create another app...`
3. Name it something like `rideshare-research`.
4. Select `script`.
5. Set the redirect URI to `http://localhost:8080`
6. Click `create app`

### 2. Copy the credentials

After the app is created:

- The short string shown under the app name is your `client id`
- The longer `secret` value is your `client secret`

### 3. Create your local env file

Copy `.env.example` to `.env` and fill in the values:

```bash
cp .env.example .env
```

Example:

```dotenv
REDDIT_CLIENT_ID=abc123
REDDIT_CLIENT_SECRET=def456
REDDIT_USER_AGENT=macos:rideshare-reddit-research:0.1.0 (by /u/your_reddit_username)
```

Your `User-Agent` should be unique and descriptive. Reddit asks developers not to use generic default user agents.

## Python Setup

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first time you run the classifier, `sentence-transformers` will download its model automatically.

## Run The Pipeline

Run both steps:

```bash
python scripts/run_pipeline.py
```

Or run them separately:

```bash
python scripts/fetch_reddit.py
python scripts/classify_posts.py
```

## Outputs

- `output/raw_posts.csv`: every unique Reddit submission returned by the configured searches
- `output/classified_posts.csv`: the same rows with model scores, labels, and reasons
- `output/report.md`: total counts by brand and month

## Tuning The Search

Edit `config/queries.yaml` to change:

- `months_back`
- target `subreddits`
- per-brand query phrases
- request pacing and pagination

If you want broader recall, add more search phrases. If you get too many false positives, narrow the query phrases before changing the classifier.

## Notes And Caveats

- Reddit search is not guaranteed to be exhaustive.
- Counts should be treated as approximate research counts.
- You should manually spot-check some `positive` and `maybe` rows before using the results in a memo or presentation.
