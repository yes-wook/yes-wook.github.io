---
layout: post
title: "Databricks와 Snowflake 아키텍처 (1) 쿼리 한 건으로 보는 기본 구조"
subtitle: "쿼리 한 건을 따라가며 보는 Control Plane, Delta Log, 드라이버와 Cloud Services"
description: "공장별 생산량을 구하는 쿼리 한 건을 따라가며 Databricks와 Snowflake가 권한 확인, 파일 선택, 집계를 각각 어디서 처리하는지 비교합니다."
date: 2026-12-31 16:06:00 +0900
categories: ["개념 노트"]
tags: [Databricks, Snowflake, Architecture, Delta Lake, Spark]
comments: true
---

## 닮아가는 두 플랫폼, 구조도 같을까?

얼마 전 [데이터 플랫폼을 비교한 글](/posts/data-ai-platform-trends/)을 쓰면서 Databricks와 Snowflake는 기능 목록만 보면 거의 비슷하다고 느꼈습니다. 둘 다 데이터 플랫폼이라고 부르고 레이크하우스를 이야기하며 Iceberg 테이블을 지원합니다. 양쪽 모두 Warehouse라는 이름의 컴퓨트에서 SQL을 실행합니다.

그래서 각각의 구조를 제대로 이해해 두려고 정리합니다. 업무에서 쓰는 Databricks를 먼저 자세히 보고 같은 일을 Snowflake에서는 어디서 맡는지 대응시켜 보겠습니다.

미리 말하면 **하는 일은 비슷하지만 그 일을 맡는 위치가 다릅니다.** 가장 눈에 띄는 차이는 읽을 파일을 고르고 실행 계획을 세우는 곳입니다. 이번 글에서는 쿼리 한 건으로 기본 구조를 비교합니다. 그 구조가 Iceberg와 운영 데이터베이스, AI를 받아들이며 어떻게 바뀌는지는 [2편](/posts/databricks-snowflake-architecture-changes/)에서 다룹니다.

```sql
SELECT plant_id, SUM(qty)
FROM production
WHERE day_key = DATE '2026-12-01'
GROUP BY plant_id;
```

공장별 하루 생산량을 구하는 가상의 쿼리입니다. AWS 환경과 일반적인 테이블을 가정합니다.

## 1) Databricks 전체 구조

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/databricks-snowflake-architecture/fig1-databricks.png' | relative_url }}" alt="Databricks 구조와 쿼리 흐름" width="1500" height="955">
  <figcaption>그림 1. Databricks에서 쿼리 한 건이 지나가는 경로입니다. 노란 상자가 실행 계획을 세우는 곳입니다.</figcaption>
</figure>

공식 구조도는 [Databricks 아키텍처 문서](https://docs.databricks.com/aws/en/getting-started/high-level-architecture)에서 볼 수 있습니다. 위 그림은 그 구조에 쿼리의 이동 경로를 더해 새로 그렸습니다.

### Control Plane과 Compute Plane

**Control Plane**은 Databricks가 자기 계정에서 운영하는 관리 영역입니다. 웹 UI, 컴퓨트 관리, Unity Catalog가 여기에 있습니다. **Compute Plane**은 데이터를 실제로 처리하는 영역입니다.

Compute Plane은 컴퓨트가 어디서 뜨는지에 따라 둘로 나뉩니다.

| | Classic | Serverless |
|---|---|---|
| 컴퓨트 위치 | 내 AWS 계정의 VPC | Databricks 계정 |
| 해당하는 SQL Warehouse | Classic, Pro | Serverless |
| 시작 시간(문서 기준) | 보통 약 4분 | 보통 2~6초 |
| 사내망 연결 | 내 VPC의 네트워크 구성을 활용 | [Serverless용 연결](/posts/serverless-internal-network-case/)을 별도로 구성 |

시작 시간은 [SQL Warehouse 유형 문서](https://docs.databricks.com/aws/en/compute/sql-warehouse/warehouse-types)의 값입니다. 어느 쪽이든 Control Plane은 Databricks 계정에 있고 달라지는 것은 컴퓨트의 위치입니다. 이제부터는 Serverless SQL Warehouse를 기준으로 설명합니다.

### 데이터는 컴퓨트 밖에 있습니다

테이블의 데이터는 클라우드 저장소에 있습니다. 보통은 내 S3 버킷이고 Serverless 워크스페이스라면 Databricks가 관리하는 [default storage](https://docs.databricks.com/aws/en/storage/default-storage)를 쓸 수도 있습니다.

Warehouse는 데이터를 읽어 계산할 뿐 보관하지 않습니다. 그래서 Warehouse를 꺼도 테이블이 그대로 남습니다.

## 2) Databricks에서 쿼리 따라가기

### 2-1. Unity Catalog: 이름을 테이블로 바꾸고 권한을 확인합니다

쿼리에 적힌 `production`은 이름일 뿐입니다. Unity Catalog는 `catalog.schema.table` 세 단계로 테이블을 찾고, 사용자에게 읽을 권한이 있는지, 데이터가 어디에 저장돼 있는지 확인합니다.

여기서 헷갈리기 쉬운 부분이 있습니다. **Unity Catalog가 알려 주는 것은 테이블의 위치입니다.** 그 안의 파일 수천 개 중 무엇을 읽을지는 다음 단계에서 정합니다.

외부 엔진이 접근할 때는 이 역할 분담이 더 잘 보입니다. Unity Catalog는 [짧게 유효한 자격 증명과 저장 위치](https://docs.databricks.com/aws/en/external-access/credential-vending)를 내주고 엔진은 그것으로 저장소의 데이터와 메타데이터를 직접 읽습니다.

### 2-2. Delta Log: 지금 유효한 파일 목록을 만듭니다

S3 폴더에 있는 Parquet 파일이 모두 현재 테이블의 데이터는 아닙니다. 수정이나 삭제로 더는 쓰지 않는 파일도 남아 있을 수 있습니다. 무엇이 유효한지는 `_delta_log`가 알려 줍니다. 파일과 로그의 구조는 [Parquet와 Delta Table 글](/posts/parquet-delta-architecture/)에서 다뤘으니 여기서는 엔진이 이 로그를 읽는 과정을 따라가겠습니다.

```text
production/
├── _delta_log/
│   ├── _last_checkpoint                    # 최근 체크포인트 번호
│   ├── 00000000000000000010.checkpoint.parquet
│   ├── 00000000000000000011.json           # 그 뒤의 커밋
│   └── 00000000000000000012.json
├── part-0001.parquet
├── part-0002.parquet
└── part-0003.parquet
```

[Delta Lake 논문](https://www.vldb.org/pvldb/vol13/p3411-armbrust.pdf)이 설명하는 읽기 순서는 이렇습니다.

1. `_last_checkpoint`에서 최근 체크포인트 번호를 찾습니다.
2. 그 뒤에 쌓인 커밋 로그를 찾습니다.
3. 체크포인트에 이후 로그를 적용합니다. `add`로 추가된 파일 중 `remove`되지 않은 것만 남습니다. 이 목록이 **스냅샷**입니다.
4. 파일별 통계로 쿼리에 필요한 파일만 고릅니다.

체크포인트가 없다면 첫 커밋부터 모두 읽어야 합니다. 체크포인트는 그때까지의 결과를 Parquet 한 벌로 정리해 둔 것입니다.

여기서는 기본이 되는 로그 방식을 설명했습니다. 최근에는 이 역할의 일부가 카탈로그로 옮겨 가고 있는데 2편에서 다시 보겠습니다.

### 2-3. 드라이버: 읽을 파일을 고르고 일을 나눕니다

Warehouse의 클러스터는 드라이버 하나와 여러 실행 노드로 이루어집니다. [Photon 논문](https://people.eecs.berkeley.edu/~matei/papers/2022/sigmod_photon.pdf)에 따르면 쿼리 계획과 스케줄링은 드라이버가 맡습니다. 파일을 고르는 곳도 Control Plane이 아니라 컴퓨트 안에 있는 드라이버입니다.

파일 선택에는 Delta Log에 기록된 파일별 최솟값과 최댓값을 씁니다. `day_key = '2026-12-01'` 조건이라면 다음과 같습니다.

| 파일 | day_key 최솟값 | day_key 최댓값 | 판단 |
|---|---|---|---|
| part-0001 | 2026-11-01 | 2026-11-30 | 건너뜀 |
| part-0002 | 2026-11-28 | 2026-12-03 | 읽음 |
| part-0003 | 2026-12-02 | 2026-12-31 | 건너뜀 |

이것이 [data skipping](https://docs.databricks.com/aws/en/delta/data-skipping)입니다. part-0002에 12월 1일 데이터가 정말 있는지는 아직 모릅니다. 통계는 없다는 것만 확실히 알려 줍니다. 그래서 날짜가 여러 파일에 흩어져 있으면 파일마다 범위가 넓어지고 건너뛸 파일이 줄어듭니다. 데이터 배치를 정리하는 [클러스터링](/posts/delta-table-optimization/)이 읽기 성능에 영향을 주는 이유입니다.

파일이 정해지면 드라이버는 실행 계획을 스테이지로 나눕니다. 스테이지는 다시 태스크로 나뉘고 각 태스크가 데이터의 한 조각(파티션)을 맡습니다.

### 2-4. 실행 노드와 Photon: 읽고, 줄이고, 섞습니다

공장별 합계를 구하려면 같은 `plant_id`를 가진 값이 한곳에 모여야 합니다. 그런데 처음 데이터를 읽을 때는 여러 노드에 흩어져 있습니다.

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/databricks-snowflake-architecture/fig3-shuffle.png' | relative_url }}" alt="셔플로 같은 공장의 값을 모으는 과정" width="1500" height="640">
  <figcaption>그림 2. 태스크마다 구한 중간 합계를 공장별로 다시 모으는 셔플입니다. 값은 가상 예시입니다.</figcaption>
</figure>

각 태스크는 먼저 자기 몫을 합칩니다. 원본 행을 전부 보내는 대신 공장별 중간 합계만 보내기 위해서입니다. 그다음 `plant_id`를 기준으로 데이터를 다시 나누는 **셔플**이 일어나고 마지막 합계를 구합니다. 스테이지의 경계가 바로 이 셔플입니다.

여기서 Spark와 Photon의 역할이 나뉩니다.

- **Spark:** 최적화기(Catalyst)가 계획을 세우고 드라이버가 태스크를 나눠 줍니다.
- **Photon:** 태스크 안에서 스캔, 필터, 집계 같은 연산을 실행합니다. C++로 작성된 벡터화 엔진이라 데이터를 한 행씩 처리하지 않고 컬럼 묶음으로 처리합니다.

[Photon이 지원하지 않는 연산](https://docs.databricks.com/aws/en/compute/photon)은 Spark 엔진이 이어받습니다. Photon은 Spark 전체를 바꾼 것이 아니라 실행 계층의 엔진을 바꾼 것에 가깝습니다.

### 2-5. AQE: 실행하면서 계획을 고칩니다

처음 세운 계획은 추정치에 기댑니다. 통계가 오래됐거나 데이터가 한쪽에 몰려 있으면 틀릴 수 있습니다.

셔플이 끝나면 실제 데이터 크기를 알 수 있습니다. [AQE(Adaptive Query Execution)](https://docs.databricks.com/aws/en/optimizations/aqe)는 이 값으로 남은 계획을 고칩니다. 작은 파티션을 합치고, 유난히 큰 파티션을 나누고, 조인 방식을 바꾸기도 합니다. 스테이지 사이에서 실제 크기를 확인할 수 있기 때문에 가능한 일입니다.

### 2-6. Warehouse를 끄면 무엇이 사라질까?

[캐시 문서](https://docs.databricks.com/aws/en/sql/user/queries/query-caching)를 기준으로 정리하면 다음과 같습니다.

| 대상 | 저장 위치 | Warehouse를 끄면 |
|---|---|---|
| 테이블 데이터, Delta Log | 클라우드 저장소 | 남음 |
| 디스크 캐시(읽은 데이터) | 노드의 로컬 SSD | 사라짐 |
| 로컬 결과 캐시 | 클러스터 메모리 | 사라짐 |
| 원격 결과 캐시(Serverless 전용) | 워크스페이스 시스템 데이터 | 남음. 유효 기간 24시간 |

컴퓨트에 붙어 있던 것만 사라집니다. 다시 켠 뒤 첫 쿼리가 평소보다 느리다면 디스크 캐시가 비어 있는 것이 원인 중 하나일 수 있습니다.

## 3) Snowflake는 어떻게 다를까?

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/databricks-snowflake-architecture/fig2-snowflake.png' | relative_url }}" alt="Snowflake 구조와 쿼리 흐름" width="1500" height="955">
  <figcaption>그림 3. 같은 쿼리가 Snowflake에서 지나가는 경로입니다. 계획을 세우는 곳이 컴퓨트 밖에 있습니다.</figcaption>
</figure>

Snowflake는 자신을 [세 계층](https://docs.snowflake.com/en/user-guide/intro-key-concepts)으로 설명합니다. 관리 서비스인 Cloud Services, 연산을 맡는 Virtual Warehouse, 그리고 저장소입니다. 세 계층 모두 Snowflake가 관리하는 환경에 있습니다. 컴퓨트 위치만 보면 Databricks의 Classic보다 Serverless에 가깝습니다.

| 하는 일 | Databricks | Snowflake |
|---|---|---|
| 권한과 이름 관리 | Unity Catalog | Cloud Services (Role 기반) |
| 유효한 파일 목록과 통계 | 저장소의 Delta Log | Cloud Services의 메타데이터 저장소 |
| **파일 선택과 계획 수립** | **Warehouse 안의 드라이버** | **Cloud Services** |
| 스캔과 집계 | 실행 노드 (Photon) | Virtual Warehouse의 워커 노드 |
| 기본 데이터 형식 | Parquet + Delta | 마이크로 파티션 |
| 동시 요청이 늘 때 | Warehouse에 클러스터 추가 | 멀티 클러스터 Warehouse |

### 차이 1. 쿼리 계획을 컴퓨트 밖에서 세웁니다

[Snowflake 논문](https://www.cs.cmu.edu/~15721-f24/papers/Snowflake.pdf)에 따르면 어떤 테이블이 어떤 파일로 이루어지는지, 각 파일의 통계가 무엇인지는 Cloud Services 안의 키-값 저장소에 있습니다. 최적화기도 같은 계층에 있어서, 여기서 필요 없는 파티션을 제외하고 계획을 완성한 뒤 워커 노드에 보냅니다.

파일별 최솟값과 최댓값으로 읽을 대상을 줄이는 원리는 Databricks와 같습니다. **그 통계를 어디에 두고 누가 읽는지**가 다릅니다.

- Databricks: 통계가 테이블 옆의 로그에 있고 컴퓨트가 읽습니다.
- Snowflake: 통계가 서비스 계층에 있고 서비스가 읽습니다.

모든 판단이 Cloud Services에서 끝나지는 않습니다. 조인 중에 알게 된 값으로 워커가 읽을 파일을 더 줄이기도 합니다.

### 차이 2. 저장 형식까지 Snowflake가 관리합니다

일반 Snowflake 테이블에 데이터를 넣으면 자동으로 [마이크로 파티션](https://docs.snowflake.com/en/user-guide/tables-clustering-micropartitions)으로 나뉩니다. 압축 전 기준 50~500MB 크기의 컬럼형 파일입니다. 사용자가 파일을 직접 다루지 않으므로 파일 크기나 압축 방식을 정할 일이 적습니다.

Delta 테이블은 공개된 형식으로 저장소에 놓입니다. Delta를 지원하는 다른 엔진도 읽을 수 있는 대신, 접근 권한과 파일 관리 방식을 이해해야 합니다. Databricks에도 자동 최적화 기능이 있으니 관리 부담이 전부 사용자에게 있다는 뜻은 아닙니다.

### 차이 3. 이름은 같은 Warehouse지만 안에 든 것이 다릅니다

SQL Warehouse에는 계획을 세우는 드라이버가 들어 있습니다. Virtual Warehouse는 전달받은 계획을 실행하는 쪽에 가깝습니다.

반면 운영할 때의 모습은 닮았습니다. 둘 다 크기를 고르고, 쓰지 않으면 멈추고, 용도별로 나눌 수 있습니다. 멈추면 로컬 캐시가 사라지고 테이블이 남는 것도 같습니다.

## 마무리

같은 쿼리를 두 플랫폼에서 따라가면 단계는 거의 같습니다. 권한을 확인하고, 유효한 파일을 찾고, 필요 없는 파일을 제외하고, 나눠서 읽고, 섞어서 합칩니다.

차이는 그 일을 맡는 곳에 있었습니다. Databricks는 공개된 형식의 데이터와 로그를 저장소에 두고 컴퓨트가 직접 읽어 판단합니다. Snowflake는 메타데이터와 계획을 서비스 계층에 모으고 컴퓨트에는 실행을 맡깁니다.

그런데 이 경계가 조금씩 움직이고 있습니다. 2편에서는 Iceberg와 Lakebase, AI가 이 구조를 어떻게 바꾸는지 살펴보겠습니다.

*논문은 각각 2016년(Snowflake), 2020년(Delta Lake), 2022년(Photon)에 발표됐습니다. 현재 제품의 세부 구현은 달라졌을 수 있습니다. 공식 문서는 2026년 12월 31일에 확인했습니다.*

## 참고자료

- [Databricks: Databricks high-level architecture](https://docs.databricks.com/aws/en/getting-started/high-level-architecture)
- [Databricks: SQL warehouse types](https://docs.databricks.com/aws/en/compute/sql-warehouse/warehouse-types)
- [Databricks: Default storage in Databricks](https://docs.databricks.com/aws/en/storage/default-storage)
- [Databricks: Unity Catalog credential vending for external system access](https://docs.databricks.com/aws/en/external-access/credential-vending)
- [Delta Lake: High-Performance ACID Table Storage over Cloud Object Stores (VLDB 2020)](https://www.vldb.org/pvldb/vol13/p3411-armbrust.pdf)
- [Photon: A Fast Query Engine for Lakehouse Systems (SIGMOD 2022)](https://people.eecs.berkeley.edu/~matei/papers/2022/sigmod_photon.pdf)
- [Databricks: Data skipping](https://docs.databricks.com/aws/en/delta/data-skipping)
- [Databricks: What is Photon?](https://docs.databricks.com/aws/en/compute/photon)
- [Databricks: Adaptive query execution](https://docs.databricks.com/aws/en/optimizations/aqe)
- [Databricks: Query caching](https://docs.databricks.com/aws/en/sql/user/queries/query-caching)
- [Snowflake: Snowflake key concepts and architecture](https://docs.snowflake.com/en/user-guide/intro-key-concepts)
- [The Snowflake Elastic Data Warehouse (SIGMOD 2016)](https://www.cs.cmu.edu/~15721-f24/papers/Snowflake.pdf)
- [Snowflake: Micro-partitions & Data Clustering](https://docs.snowflake.com/en/user-guide/tables-clustering-micropartitions)
