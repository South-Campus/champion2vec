# Dataset Explanation

* **Ultimate events (10M rows):** [https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m](https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m)
* **Basic matches (events view, 10k):** [https://huggingface.co/datasets/gptilt/lol-basic-matches-challenger-10k](https://huggingface.co/datasets/gptilt/lol-basic-matches-challenger-10k)

---

## High-level Summary

* **Match coverage:** Both datasets cover **10,000 matches** in total. For each **region**, the number of matches in the basic dataset matches the corresponding split in the ultimate dataset.
* **Event coverage:** Both datasets contain the **same distinct event types**. The only event type **not present** in the ultimate dataset is `PARTICIPANT_FRAME`. For any given match, the **count of events is the same** across the two datasets.
* **Participants:** `participantId` values are identical between datasets for the same matches.
* **Participant mapping (participants_region_americas):** There exists a mapping of `participantId`–`matchId`–`championId`–`championName` ("participants_region_americas datasetinde participantId-matchId-championId-championName eşleşmesi var").

---

## Schema Differences

### Columns only in the **basic** dataset

These appear as single, unsuffixed player-state columns:

* `championStats`
* `currentGold`
* `jungleMinionsKilled`
* `minionsKilled`
* `totalGold`
* `xp`

### Ultimate dataset expands player-state **per participant**

The ultimate dataset breaks out several player-state columns into **ten** per-participant columns (suffixes `_1` … `_10`), corresponding to the unsuffixed columns in the basic dataset:

* `championStats_1 … championStats_10` ↔︎ `championStats`
* `currentGold_1 … currentGold_10` ↔︎ `currentGold`
* `jungleMinionsKilled_1 … jungleMinionsKilled_10` ↔︎ `jungleMinionsKilled`
* `minionsKilled_1 … minionsKilled_10` ↔︎ `minionsKilled`
* `totalGold_1 … totalGold_10` ↔︎ `totalGold`
* `xp_1 … xp_10` ↔︎ `xp`

### Additional per-participant detail only in **ultimate**

* **Identities & spells:** `championId_1 … _10`, `summoner1Id_1 … _10`, `summoner2Id_1 … _10`
* **Runes:** `rune_primary_{0..3}_1 … _10`, `rune_secondary_{0..1}_1 … _10`, `rune_shard_{offense,flex,defense}_1 … _10`
* **Positions:** `positionX_1 … _10`, `positionY_1 … _10`
* **Inventory:** `inventoryCounts_1 … _10`, `inventoryIds_1 … _10`
* **Levels:** `level_1 … _10`

### Extra match/meta fields in **ultimate**

* `gameStartTimestamp`, `gameVersion`, `platformId`, `matchId`

### Common event-level columns

Present in both datasets (non-exhaustive):
`afterId`, `beforeId`, `bounty`, `buildingType`, `damageStats`, `eventId`, `featType`, `featValue`, `goldGain`, `goldPerSecond`, `inventoryCounts`, `inventoryIds`, `itemId`, `killStreakLength`, `killType`, `killerId`, `killerTeamId`, `laneType`, `level`, `levelUpType`, `matchId`, `monsterSubType`, `monsterType`, `multiKillLength`, `name`, `numberOfAssists`, `participantId`, `positionX`, `positionY`, `shutdownBounty`, `skillSlot`, `teamId`, `timeEnemySpentControlled`, `timestamp`, `towerType`, `type`, `victimDamageDealt`, `victimDamageReceived`, `victimId`, `wardType`, `winningTeam`, `region`.

> Note: In the ultimate dataset, if a column exists both as an **event-level** field and as per-participant expansions, the unsuffixed event-level field remains and the `_1 … _10` variants provide the concurrent snapshot for each participant at that event timestamp.

---

## Practical Guidance


* Use **ultimate** when you need **per-participant snapshots** (runes, inventory, positions, gold/xp by participant) at each event timestamp.
* Use **basic** when you only need **event-level facts** plus a single view of player-state (unsuffixed columns) without the per-participant expansion.

### Matching rows across datasets

* Join on `matchId` + `eventId` (and `timestamp` if needed). The set of events and their counts per match are the same; only the granularity of participant fields differs.

### Region consistency

* Filters by region should align: the number of matches per region in the basic dataset mirrors the ultimate dataset.

### Participant mapping

* Use the **participants_region_americas** mapping to look up `participantId` → (`championId`, `championName`) within a `matchId`.


---

## Caveats

* `PARTICIPANT_FRAME` events do not exist in the ultimate dataset.

---

