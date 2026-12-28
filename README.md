# mera-news-clustering

Many publications report the same event. This job finds the articles that do, and groups them into one story. It is the clustering job of Mera News, by Mera Labs B.V.

## Where this fits

Most people want [mera-app](https://github.com/Mera-News/mera-app), the Mera News app, or [mera-news-pod](https://github.com/Mera-News/mera-news-pod), Mera News on your own computer.
This repository is for people who run [mera-news-data-server](https://github.com/Mera-News/mera-news-data-server) and want its stories grouped.

The one-command pod setup does not use this job. It keeps its articles in a store on your computer, and this job needs the MongoDB database of the data server's server setup.

## What it does

The job reads the articles of the last 48 hours from that database, compares their embeddings with HDBSCAN, and writes the groups back into the same database. It runs once and exits. It does not call the data server and the data server does not call it.

## Run it on a CPU

You need:

- The MongoDB database that mera-news-data-server uses, with articles in it.
- Python 3.14.
- No GPU.
- On Linux on an ARM processor, a C compiler and the Python 3.14 headers: HDBSCAN has no ready-made package there, so `pip` compiles it.

```
git clone https://github.com/Mera-News/mera-news-clustering.git
cd mera-news-clustering
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
export MONGODB_URI="mongodb+srv://user:password@host/database"
MIN_SIMILARITY=0.88 .venv/bin/python -m src.job_main_mongo
```

`MONGODB_URI` is the one your data server uses. It must name the database (the part after the host, here `database`). Without one the job retries for about two minutes and exits with an error.

The last lines of the output include `run_summary`. Its `multiArticleClusters` field is the number of groups of two or more articles.

A CPU is enough for a small set of feeds. The time grows much faster than the number of articles. On an Apple silicon laptop the grouping step took about 4 seconds for 2,000 articles, 25 seconds for 5,000 and 100 seconds for 10,000, on test data. For far more articles than that, use a GPU.

### Choose `MIN_SIMILARITY`

Always set it for a small set of feeds. HDBSCAN joins articles that are nearer to each other than to the rest, however far apart they are. Among a few hundred articles that puts unrelated ones in one group, such as a rowing result and a chess result. `MIN_SIMILARITY` removes every article that is not close enough to the most central one of its group.

The right value depends on your embedding model. `0.88` is a starting point for `nomic-embed-text`. On 478 English articles from eight British publishers, about half of the groups mixed different events without it. With it, about eight in ten held one event, judged by eye. `0.93` did about as well for `multilingual-e5-small`. For another model, run the job, read some groups, and raise the value while you see unrelated articles together.

## Run it every hour

The data server fetches feeds at :00 and builds its headlines at :20, so run the job at :10. On Linux, add these lines with `crontab -e`, with your own connection string, value and folder:

```
MONGODB_URI=mongodb+srv://user:password@host/database
MIN_SIMILARITY=0.88
10 * * * * cd "$HOME/mera-news-clustering" && flock -n clustering.lock .venv/bin/python -m src.job_main_mongo >> clustering.log 2>&1
```

`flock` stops a second run from starting while one is still going. The job has no lock of its own outside Google Cloud Run Jobs (see `CHAIN_GCP_PROJECT` below).

## What changes in the news API after a run

Without this job every article stands alone. After a run:

- `relatedArticles` and `relatedArticlesPage` list the other articles of a story.
- `newsClusterForArticle` and `clusterMembershipsForArticles` return the story an article is in.
- `articleIdsForPersona` returns each article's `stableClusterId` in `matchMeta`. It stays the same from run to run.
- From the next headline build (`link-all-topics-to-clusters`, at :20), headlines such as `topHeadlinesForCountry` list a story once, with its `clusterSize`.

The news API keeps some answers in memory for a while, so a change can take up to an hour to show, or until you restart it.

Known limits: a group can still hold different events, and one story can end up split across several groups. In a large set of articles, `CLUSTER_SELECTION_EPSILON=0.30` merges more of the split ones. Much higher values join unrelated stories.

A program that shows one article per group hides the others, so a wrong group hides news. Check your groups before you rely on them.

## What it reads and writes

| Collection | What the job does |
|---|---|
| `news-article` | Reads `_id`, `article_url`, `createdAt` and `embedding_article_data_text_matching`. Sets `processingStatus` to `aggregation_successful`, and sets `aggregationCompletedAt` and `updatedAt`, on every article in the window. |
| `news-cluster` | Writes one document per cluster: `_id`, `clusterSize`, `clusteringRunId`, `createdAt`, `updatedAt`, and `stableClusterId` for clusters of two or more articles. |
| `cluster-article-link` | Writes one document per article in a cluster: `_id`, `clusterId`, `articleId`, `confidence`, `createdAt`, `clusteringRunId`. |

The schemas live in mera-news-data-server (`libs/mera-models/src/models/`). The file `tests/contract/collections.json` in this repository states the shapes the job shares with it, and the two must change together.

## Run it with Docker

```
docker build -f Dockerfile.clustering -t mera-news-clustering .
docker run --rm -e MONGODB_URI="mongodb+srv://user:password@host/database" -e MIN_SIMILARITY=0.88 -e CLUSTERING_GPU=false mera-news-clustering
```

The image is linux/amd64 and large, about 6 to 8 GB, because it carries the GPU libraries even when it runs on a CPU. On another architecture, build it with `docker buildx build --platform=linux/amd64`. To stay free of NVIDIA's libraries, run from source as above.

## GPU (optional)

Running on a GPU needs a linux/amd64 host with an NVIDIA driver for CUDA 12, and `CLUSTERING_GPU=true`, which is the default in the Docker image. The image then starts the job through `python -m cuml.accel`, which runs the same HDBSCAN code on the GPU. With `CLUSTERING_GPU=true` and no GPU the job fails at boot.

The GPU image installs NVIDIA's CUDA libraries from PyPI. Those libraries are proprietary and come under NVIDIA's own licence terms, not this repository's licence. `LICENSE-EXCEPTIONS.md` lets you pass on the software combined with them. The CPU install (`requirements.txt`) uses none of them.

## Configuration

Settings are environment variables, read in `src/config.py`. Names are case sensitive.

| Variable | Default | What it does |
|---|---|---|
| `MONGODB_URI` | empty | Connection string. Must include the database name. |
| `MONGODB_MAX_POOL_SIZE` | `1` | Size of the driver's connection pool. Raise it for `DB_WRITE_CONCURRENCY` to take effect. |
| `MONGODB_READ_PREFERENCE` | `primary` | Read preference for the window read. |
| `MONGODB_COMPRESSORS` | `zstd` | Wire compression. Empty disables it. The job refuses to start if the driver cannot use the compressor. |
| `CLUSTER_WINDOW_HOURS` | `48` | How far back the job reads articles. |
| `MIN_CLUSTER_SIZE` | `2` | HDBSCAN `min_cluster_size`. |
| `MIN_SAMPLES` | `1` | HDBSCAN `min_samples`. |
| `CLUSTER_SELECTION_METHOD` | `eom` | HDBSCAN `cluster_selection_method`. |
| `CLUSTER_SELECTION_EPSILON` | `0.0` | HDBSCAN `cluster_selection_epsilon`. A value of 0 or less leaves it at the HDBSCAN default. |
| `MIN_SIMILARITY` | `0.0` | Lowest cosine similarity, up to 1, that an article may have to the most central article of its group. Articles below it stand alone. 0 turns it off. |
| `CLUSTERING_GPU` | `false` in code, `true` in the Docker image | In the Docker image, `true` starts the job under `cuml.accel` and needs a GPU. Outside the image it is only reported in the logs. |
| `PERSIST_SINGLETON_CLUSTERS` | `true` | When `false`, articles that match nothing get no cluster and no link. They are still stamped. |
| `PERSIST_LEGACY_WIPE_FIRST` | `false` | When `true`, deletes both cluster collections before inserting, instead of the generation swap described below. |
| `STABLE_MIN_SHARED` | `2` | Articles a new cluster must share with a previous one to inherit its `stableClusterId`. |
| `STABLE_MIN_OVERLAP_RATIO` | `0.5` | The overlap must also be at least this share of the smaller of the two clusters. |
| `FETCH_BATCH_SIZE` | `2000` | Cursor batch size for the window read. |
| `FETCH_PARALLELISM` | `4` | Number of `createdAt` ranges the window read fetches in parallel. |
| `DB_WRITE_BATCH_SIZE` | `2000` | Documents per insert. |
| `DB_WRITE_CONCURRENCY` | `4` | Parallel insert workers, capped by `MONGODB_MAX_POOL_SIZE`. |
| `DB_WRITE_PAUSE_S` | `0.0` | A value above 0 switches to sequential inserts with this pause between batches. |
| `STAMP_BATCH_SIZE` | `10000` | Articles per update when stamping the window. |
| `LOG_LEVEL` | `info` | `info`, `warn` or `error`. |
| `CHAIN_GCP_PROJECT` | empty | Google Cloud project for the Cloud Run Jobs singleton guard. |
| `CHAIN_GCP_REGION` | `europe-west1` | Region for the same guard. |
| `CLOUD_RUN_JOB`, `CLOUD_RUN_EXECUTION` | unset | Set by Cloud Run Jobs. |
| `JOB_ENTRYPOINT` | `src.job_main_mongo` | Docker image only: the module the image runs. |

The singleton guard lists the job's executions through the Cloud Run Jobs API and exits quietly if an older execution is still running. It does nothing unless `CLOUD_RUN_JOB`, `CLOUD_RUN_EXECUTION`, `CHAIN_GCP_PROJECT` and `CHAIN_GCP_REGION` are all set.

With `PERSIST_SINGLETON_CLUSTERS=false` only real stories are written, which keeps the two cluster collections much smaller.

## How it works

1. The job reads the articles created in the last 48 hours that have a non-empty `embedding_article_data_text_matching` vector.
2. Articles with the same `article_url` are collapsed to one, keeping the newest.
3. Each vector is normalised to unit length (L2). HDBSCAN then runs with `min_cluster_size=2`, `min_samples=1`, the `eom` selection method and euclidean distance. On unit vectors, euclidean distance orders pairs the same way as cosine distance.
4. With `MIN_SIMILARITY` set, each article too far from the most central one of its cluster leaves it.
5. Each article left out becomes a cluster of one.
6. Clusters of two or more articles keep a `stableClusterId` across runs. A new cluster inherits the id of a previous cluster when they share enough members (`STABLE_MIN_SHARED`, `STABLE_MIN_OVERLAP_RATIO`). Otherwise it gets a new id.
7. The new clusters and links are inserted first, then the documents of earlier runs are deleted by `clusteringRunId`. Readers never see an empty collection during a run.
8. Every article in the window is stamped.

## Logs

The job writes one JSON object per line to stdout. The levels are `info` for the run narrative, `warn` for recoverable problems such as a database retry, and `error` for failures that stop the run. There is no `debug` level.

The line with the message `run_summary` closes a run. Its main fields are `windowArticles`, `clusters`, `multiArticleClusters`, `singletons`, `stableCarried`, `stableMinted`, `maxClusterSize`, `clusteringRunId` and the stage timings (`fetchMs`, `fitMs`, `persistMs`, `durationMs`).

The job exits non-zero only when the infrastructure fails: the database is unreachable or a read or write fails, the configuration cannot be used (for example a compressor the driver cannot load), or the clustering library does not start. An empty window is a normal exit.

## Checking a dependency upgrade

`src.equivalence_main` tells you whether a dependency upgrade changed the clustering. It fits the same window with fixed settings and stores the labels in the `ml-equivalence-run` collection. Run it against a copy of the data, not the live database.

1. With the old image or environment, set `EQUIV_TAG=a` and `EQUIV_WINDOW_END` to a fixed timestamp such as `2026-10-31T12:00:00+00:00`, and run `python -m src.equivalence_main`.
2. With the new one, run the same with `EQUIV_TAG=b` and the same `EQUIV_WINDOW_END`.
3. Run it with `EQUIV_COMPARE=a,b`. The `equivalence_verdict` log line says `IDENTICAL` or `DIFFERENT`.
4. Run it with `EQUIV_DROP=true` to empty the collection.

The other settings are `EQUIV_EPSILONS` (default `0,0.30`), `EQUIV_MAX_ROWS` (default `0`, the whole window) and `EQUIV_SEED` (default `17`). It never writes clusters and never stamps articles.

## Development

```
make setup
make test
.venv/bin/ruff check .
```

`make setup` creates `.venv` with the test tools. The pure tests need nothing else. The integration tests start a real `mongod`: set `MONGOD_BIN` to the path of a MongoDB 8.x server binary, or put `mongod` on your path. Tests run with coverage, and the gate is in `pyproject.toml`. The image end-to-end test and the licence check run in CI.

## Licence

Copyright Mera Labs B.V.

This code is open source under the GNU Affero General Public License v3.0 (AGPL-3.0-only). See `LICENSE`.

In short: you may run it, change it, share it and sell it. If you pass it on, changed or not, you
must offer the people who get it the source code under the same licence. If you change it and let
people use your version over a network, you must offer them its source code too. Running an unchanged
copy as a service does not require that. This summary is not the licence. The `LICENSE` file is.

`LICENSE-EXCEPTIONS.md` adds a permission for the NVIDIA libraries of the GPU image.

The licence does not cover the Mera News and Mera Protocol names and logos. See `TRADEMARK.md`.
To use the code without sharing your own, see `COMMERCIAL.md`.
To contribute, see `CONTRIBUTING.md`.

## Contributing

Issues and pull requests are welcome. See `CONTRIBUTING.md`.

Follow Mera News on [LinkedIn](https://www.linkedin.com/company/mera-labs-b-v/), [Instagram](https://www.instagram.com/mera_news_nl), [X](https://x.com/meranewsnl), [YouTube](https://www.youtube.com/@MeraLabsBV) and [Reddit](https://www.reddit.com/r/MeraNews/). It is made by [Abhijeet Chakraborty](https://www.linkedin.com/in/abhijeet1403/) in Amsterdam.
