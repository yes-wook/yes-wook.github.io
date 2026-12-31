---
layout: post
title: "Databricks와 Snowflake 아키텍처 (2) 2026년에 보는 변화 방향"
subtitle: "Iceberg, Lakebase, AI가 들어오며 달라지는 구조"
description: "Iceberg와 카탈로그, Lakebase와 LTAP, AI 에이전트가 Databricks와 Snowflake의 구조를 어떻게 바꾸는지 공식 문서를 바탕으로 정리합니다."
date: 2026-12-31 16:16:00 +0900
categories: ["개념 노트"]
tags: [Databricks, Snowflake, Architecture, Iceberg, Lakebase]
comments: true
---

## 기본 구조가 움직이고 있습니다

[1편](/posts/databricks-snowflake-architecture/)에서는 쿼리 한 건으로 두 플랫폼의 기본 구조를 비교했습니다. 짧게 정리하면 이렇습니다.

- **Databricks:** 공개된 형식의 데이터와 로그가 저장소에 있고, 컴퓨트 안의 드라이버가 직접 읽어 계획을 세웁니다.
- **Snowflake:** 메타데이터와 계획이 Cloud Services에 모여 있고, Virtual Warehouse는 실행을 맡습니다.

그런데 최근 문서를 보면 이 경계가 조금씩 움직입니다. Iceberg를 함께 지원하고, Postgres를 안으로 들이고, 에이전트가 쿼리를 만듭니다. 이 변화들이 구조의 어디를 바꾸는지 하나씩 보겠습니다.

## 1) Iceberg가 바꾸는 것: 카탈로그의 역할

두 플랫폼이 닮아 보이는 이유 중 하나가 Iceberg입니다. 구조를 보면 Iceberg를 지원할 때 파일 형식이 하나 늘어나는 데 그치지 않고 **카탈로그가 하는 일**도 함께 커집니다.

### 1-1. Iceberg에는 "지금 버전"을 가리키는 곳이 필요합니다

Delta와 Iceberg는 모두 Parquet 파일에 메타데이터를 더해 관리하지만 현재 상태를 찾는 방법은 다릅니다.

| | Delta (기본 로그 방식) | Iceberg |
|---|---|---|
| 상태 기록 | 번호가 붙은 커밋 로그와 체크포인트 | 변경할 때마다 새로 만드는 메타데이터 파일 |
| 파일 목록 | 로그의 `add`, `remove` | 스냅샷 → 매니페스트 목록 → 매니페스트 |
| 현재 버전 찾기 | 로그에서 가장 최근 번호 | 카탈로그가 가리키는 메타데이터 파일 |
| 커밋 | 다음 번호의 로그를 추가 | 카탈로그의 포인터를 새 파일로 교체 |

[Iceberg 스펙](https://iceberg.apache.org/spec/)에서 커밋은 메타데이터 파일을 가리키는 **포인터를 한 번에 바꾸는 일**입니다. 그 포인터를 카탈로그가 관리하므로 여러 엔진이 같은 테이블에 쓰려면 같은 카탈로그에 물어봐야 합니다. (표의 파일 목록 구조는 스펙 v1~v3 기준입니다.)

### 1-2. Databricks는 테이블 상태를 카탈로그로 올립니다

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/databricks-snowflake-architecture/fig4-iceberg.png' | relative_url }}" alt="Iceberg와 카탈로그로 가까워지는 두 플랫폼" width="1500" height="790">
  <figcaption>그림 1. Databricks는 카탈로그의 역할을 키우고 Snowflake는 저장 형식을 여는 방향을 단순화했습니다.</figcaption>
</figure>

1편에서는 컴퓨트가 저장소의 Delta Log를 읽어 현재 상태를 알아냈습니다. [Catalog commits](https://docs.databricks.com/aws/en/delta/catalog-managed-commits)를 켜면 커밋 조율이 파일 시스템에서 Unity Catalog로 옮겨 갑니다. Delta와 Iceberg 관리형 테이블 모두에 적용할 수 있습니다.

달라지는 점은 세 가지입니다.

- **여러 테이블을 한 번에 커밋할 수 있습니다.** 로그가 테이블마다 따로 있을 때는 어려웠던 일입니다.
- **계획을 더 빨리 시작합니다.** 테이블 수준의 메타데이터를 저장소 대신 Unity Catalog에서 바로 받습니다.
- **외부 엔진의 쓰기도 조율합니다.** Spark, Flink, Trino 같은 엔진이 [Iceberg REST Catalog API](https://docs.databricks.com/aws/en/external-access/iceberg)로 들어와도 같은 카탈로그를 거칩니다.

Catalog commits를 켜면 **"현재 버전이 무엇인가"를 정하는 권한**은 카탈로그로 옮겨 가지만 쿼리 계획까지 Control Plane으로 옮겨 가지는 않습니다.

### 1-3. Snowflake는 저장소를 밖으로 엽니다

Snowflake는 반대쪽에서 출발합니다. 메타데이터는 처음부터 서비스 계층에 모여 있었지만 저장 형식은 닫혀 있었습니다. 이제는 테이블을 Iceberg로 만들 수 있고, 파일을 둘 곳도 [Snowflake 관리 저장소와 내 클라우드 저장소](https://docs.snowflake.com/en/user-guide/tables-iceberg-storage) 중에서 고릅니다.

여기서 **Horizon Catalog**라는 이름이 나옵니다. 외부 저장소를 읽으려고 만든 기능처럼 보이지만 범위가 더 넓습니다. [공식 문서](https://docs.snowflake.com/en/user-guide/snowflake-horizon)는 데이터 검색, 민감 정보 보호, 품질, 리니지, 업무 의미까지 다루는 카탈로그로 설명합니다. Databricks에서는 Unity Catalog가 가장 가깝습니다.

권한 관리는 Horizon이 나오기 전부터 있었습니다. Snowflake에는 Role에 권한을 주고 사용자에게 Role을 주는 [역할 기반 접근 제어(RBAC)](https://docs.snowflake.com/en/user-guide/security-access-control-overview)가 있고 지금도 그대로 씁니다. 1편 그림에서 Cloud Services 안에 있던 "인증 · 접근 제어"가 이것입니다. Horizon은 이 권한 관리에 검색, 리니지, 외부 엔진 연결 등을 더해 묶은 이름으로 이해하면 됩니다.

Iceberg와 관련해서는 양방향의 문 역할을 합니다.

- **밖에서 안으로:** Spark 같은 외부 엔진이 [Iceberg REST API](https://docs.snowflake.com/en/user-guide/tables-iceberg-access-using-external-query-engine-snowflake-horizon)로 Snowflake 관리형 Iceberg 테이블을 읽고 씁니다. Virtual Warehouse를 거치지 않지만 Snowflake의 사용자와 Role로 권한을 확인합니다. 이 API를 위해 오픈소스 카탈로그인 Apache Polaris를 통합했습니다.
- **안에서 밖으로:** [catalog-linked database](https://docs.snowflake.com/en/user-guide/tables-iceberg-catalog-linked-database)로 AWS Glue 같은 외부 카탈로그를 연결해 그쪽 Iceberg 테이블을 Snowflake에서 사용합니다.

외부 저장소의 파일에 접근하는 일 자체는 external volume 같은 별도 설정이 맡습니다. Horizon은 어떤 테이블이 있는지, 누가 쓸 수 있는지, 무슨 뜻인지를 관리합니다.

두 플랫폼의 문서를 나란히 놓고 보면 Databricks는 열린 파일에서 출발해 카탈로그의 역할을 키우고, Snowflake는 모아 둔 메타데이터에서 출발해 파일을 여는 방향으로 움직이는 것으로 보입니다.

### 1-4. 쓸 수 있는지는 테이블의 주인이 정합니다

"Iceberg를 지원한다"는 말만으로는 쓰기까지 되는지 알 수 없습니다. 그 테이블을 **어느 카탈로그가 관리하는지** 봐야 합니다.

| 테이블을 관리하는 카탈로그 | Databricks에서 | Snowflake에서 |
|---|---|---|
| Unity Catalog (관리형 Iceberg) | **읽기, 쓰기** | 외부 테이블로 연결해 읽기, 쓰기 |
| Snowflake (Horizon Catalog) | 읽기만 | **읽기, 쓰기** |
| AWS Glue 등 외부 카탈로그 | 읽기만 | 읽기, 쓰기 |

Databricks에서도 Unity Catalog가 관리하는 Iceberg 테이블에는 쓸 수 있습니다. Spark나 Trino 같은 [외부 엔진도](https://docs.databricks.com/aws/en/external-access/iceberg) Unity Catalog를 통해 쓸 수 있습니다. 다른 카탈로그가 관리하는 [foreign Iceberg 테이블](https://docs.databricks.com/aws/en/iceberg/)은 Databricks에서 읽기만 됩니다.

Snowflake는 외부 카탈로그가 관리하는 테이블에도 [쓰기를 지원합니다](https://docs.snowflake.com/en/user-guide/tables-iceberg-externally-managed-writes). 예를 들어 Unity Catalog의 관리형 Iceberg 테이블에 쓰는 과정은 이렇습니다.

1. Snowflake가 Unity Catalog에 접속합니다. Databricks의 서비스 주체에 부여된 권한만큼만 접근합니다.
2. Unity Catalog가 저장소에 접근할 임시 자격 증명을 내줍니다.
3. Snowflake가 새 데이터 파일을 저장소에 씁니다.
4. Unity Catalog에 커밋을 요청합니다. 받아들여지면 새 버전이 됩니다.

파일은 Snowflake가 쓰지만 확정은 주인인 Unity Catalog가 합니다. 외부 접근 허용과 권한 부여를 먼저 해야 하며, 설정 순서는 [Snowflake 튜토리얼](https://docs.snowflake.com/en/user-guide/tutorials/tables-iceberg-set-up-bidirectional-access-to-unity-catalog)에 있습니다.

그렇다면 Snowflake가 관리하는 테이블을 Databricks에서 수정할 수 없는 것은 권한이 없어서일까요? Horizon에서 쓰기 권한을 주더라도 Databricks는 foreign Iceberg 테이블을 읽기 전용으로 다룹니다. Horizon은 외부 엔진의 쓰기를 받아 주므로 Iceberg 형식의 한계도 아닙니다. Databricks가 그 방향의 쓰기를 아직 지원하지 않기 때문입니다.

결국 다른 플랫폼의 테이블에 쓰려면 주인 카탈로그가 준 권한과 그 카탈로그에 커밋을 요청할 수 있는 엔진이 모두 필요합니다. 양쪽에서 모두 수정해야 하는 테이블이라면 어느 카탈로그를 주인으로 둘지부터 정해야 합니다. 카탈로그와 테이블 설정에 따라 세부 지원 범위는 다릅니다.

쓸 수 있다고 해서 가려 둔 컬럼까지 다른 엔진에서 똑같이 가려지는 것은 아닙니다. 마스킹 정책이 적용되는 경로는 [데이터 플랫폼 비교 글](/posts/data-ai-platform-trends/)의 비고 ④에 정리했습니다.

## 2) 운영 데이터베이스까지 들어옵니다

1편에서 본 구조는 많은 행을 훑는 분석(OLAP)에 맞춰져 있습니다. 주문 한 건을 저장하고 바로 읽는 일(OLTP)은 보통 별도 데이터베이스가 맡았고, 두 곳을 CDC 파이프라인으로 이었습니다. 두 플랫폼은 이제 Postgres를 안으로 들여왔지만 분석과 잇는 방식은 꽤 다릅니다.

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/databricks-snowflake-architecture/fig5-oltp.png' | relative_url }}" alt="운영 데이터를 분석으로 잇는 두 방식" width="1500" height="980">
  <figcaption>그림 2. 운영 데이터를 분석으로 잇는 두 방식입니다. Lakehouse//RT의 Lakebase 직접 조회는 2026년 12월 기준 Beta입니다.</figcaption>
</figure>

### 2-1. Databricks Lakebase: Postgres에서도 저장과 연산을 나눕니다

일반적인 Postgres는 서버 한 대가 쿼리도 처리하고 변경 로그(WAL)와 데이터 파일도 관리합니다. [Lakebase](https://docs.databricks.com/aws/en/oltp/projects/architecture)는 이것을 나눕니다.

- **Postgres 컴퓨트:** 쿼리를 실행합니다. 영구 데이터를 갖지 않아서 껐다 켜거나 크기를 바꿀 수 있습니다.
- **Safekeeper:** WAL을 받습니다. 정해진 수 이상이 기록을 확인하면 커밋이 끝납니다.
- **Pageserver:** WAL을 적용해 데이터 페이지를 만들고 오브젝트 저장소에 보관합니다.

여기서 **페이지**는 Postgres가 데이터를 저장하는 단위입니다. 기본 크기는 8KB이고 한 페이지에 여러 행이 들어갑니다. 주문 한 건의 값이 한곳에 붙어 있어 그 주문만 읽거나 고치기에 좋습니다. Parquet 파일 안의 Page와는 이름만 같습니다.

SQL Warehouse를 꺼도 테이블이 남는 것과 같은 원리가 운영 데이터베이스에도 적용된 셈입니다.

### 2-2. LTAP: 같은 저장소를 분석 엔진도 읽습니다

Lakebase와 레이크하우스를 통합하는 구조가 [LTAP(Lake Transactional/Analytical Processing)](https://docs.databricks.com/aws/en/oltp/projects/ltap-overview)입니다. 제품 하나의 이름이 아니라 여러 기능으로 구현하는 아키텍처입니다.

저장 계층이 핵심입니다. Lakebase가 데이터를 오브젝트 저장소로 내릴 때 행 중심의 Postgres 데이터를 **Parquet 컬럼 형식으로도 변환**합니다. 분석 엔진은 이 컬럼 데이터를 읽습니다.

방금 커밋돼 아직 변환되지 않은 데이터도 함께 읽습니다. 분석 엔진이 Postgres에 현재 로그 위치(LSN)만 물어본 뒤, 모자란 최근 변경분을 Pageserver에서 읽어 합칩니다. 그래서 Postgres 컴퓨트에 분석 부하를 거의 주지 않고 최신 상태를 조회할 수 있습니다.

"한 벌"이라는 말은 **논리적으로** 한 벌이라는 뜻입니다. 물리적으로는 행으로 묶은 Postgres 페이지와 컬럼으로 묶은 Parquet이 함께 있습니다. 저장 형태는 두 가지지만 데이터베이스가 두 개는 아닙니다. 각 테이블에 쓰는 쪽도 Lakebase와 레이크하우스 중 하나로 정해집니다.

| 데이터 | 앱(Postgres)이 읽는 곳 | 분석 엔진이 읽는 곳 |
|---|---|---|
| Parquet으로 변환된 데이터 | Postgres 페이지 | Parquet |
| 방금 커밋돼 변환 전인 데이터 | Postgres 페이지 | Pageserver에서 읽어 Parquet과 합침 |

**저장공간은 두 배가 될까요?** 한 형태만 둘 때보다는 더 듭니다. 다만 컬럼 형식은 압축이 잘 되고 인덱스는 변환하지 않습니다. 운영 데이터를 CDC로 분석용 테이블에 복사해 왔다면 원래도 두 번 저장하고 있었습니다. LTAP는 저장공간보다 파이프라인과 지연을 주로 줄입니다. 실제로 얼마나 늘어나는지는 문서에서 수치를 찾지 못했으니 직접 재 봐야 합니다.

아직 완성된 그림은 아닙니다. 2026년 12월 문서 기준으로 Unity Catalog 등록과 synced table은 정식 기능(GA)이고, 위에서 설명한 Lakehouse//RT의 Lakebase 직접 조회는 **Beta**입니다.

### 2-3. Snowflake: Postgres를 두고 변경분을 복제합니다

[Snowflake Postgres](https://docs.snowflake.com/en/user-guide/snowflake-postgres/about)는 전용 VM과 연결된 디스크에서 Postgres를 실행합니다. 공식 문서도 Snowflake의 다른 부분보다 전통적인 구조라고 설명합니다. 기존 Postgres와의 호환성과 성능을 살린 선택입니다.

분석과는 [데이터 미러링](https://docs.snowflake.com/en/user-guide/snowflake-postgres/postgres-data-mirroring)으로 잇습니다. 변경분을 Snowflake 테이블로 계속 복제하는 기능으로, 2026년 10월에 [GA](https://docs.snowflake.com/en/release-notes/2026/other/2026-10-15-postgres-data-mirroring-ga)가 됐습니다. 별도 CDC 서비스를 운영하지 않아도 되고, 아직 합쳐지지 않은 변경은 약 30초 지연으로 `$live` 뷰에서 볼 수 있습니다.

Snowflake 안에서 트랜잭션을 처리하는 방법으로는 행 기반 저장 엔진을 쓰는 [Hybrid table](https://docs.snowflake.com/en/user-guide/tables-hybrid)도 있습니다.

| | Databricks LTAP | Snowflake Postgres + 미러링 |
|---|---|---|
| Postgres 저장소 | 컴퓨트와 분리된 저장 계층 | 인스턴스에 연결된 디스크 |
| 분석용 데이터 | 저장 계층이 만든 컬럼 데이터 | Snowflake 테이블로 복제한 사본 |
| 최신성 | 커밋 직후 조회 (Beta) | `$live` 뷰 기준 약 30초 |
| 한마디로 | 한 데이터를 두 형태로 보여 줌 | 한 데이터를 다른 테이블로 복제 |
| 생각할 점 | 기능별 출시 상태가 다름 | 사본의 지연과 비용을 관리 |

## 3) 컴퓨트도 용도별로 나뉩니다

1편에서는 Warehouse를 한 종류처럼 다뤘지만, 최근에는 쿼리 성격에 따라 엔진이 나뉘고 있습니다.

| 필요한 것 | Databricks | Snowflake |
|---|---|---|
| 1초 미만의 응답과 많은 동시 조회 | [Lakehouse//RT](https://docs.databricks.com/aws/en/compute/sql-warehouse/real-time) (Public Preview) | [Interactive warehouse](https://docs.snowflake.com/en/user-guide/interactive) |
| 크기와 확장을 덜 신경 쓰기 | [Serverless SQL Warehouse의 IWM](https://docs.databricks.com/aws/en/compute/sql-warehouse/warehouse-behavior) | [Adaptive Warehouse](https://docs.snowflake.com/en/user-guide/warehouses-adaptive) |

특히 Adaptive Warehouse는 1편에서 설명한 모습과 다릅니다. 크기, 클러스터 수, 자동 중지를 사용자가 정하지 않습니다. 한 계정의 Adaptive Warehouse들은 그 계정 전용의 공유 컴퓨트 풀을 함께 쓰고 비용도 쿼리 단위로 계산합니다. Warehouse는 내가 켜고 끄는 클러스터보다 작업을 묶는 이름에 가까워지고 있습니다.

## 4) AI는 이 구조의 어디에 붙을까?

두 플랫폼 모두 자연어로 데이터를 묻는 기능과 에이전트를 내놓았습니다. [Genie Agent](https://docs.databricks.com/aws/en/genie-agents/)는 Unity Catalog에 등록된 데이터를 대상으로 질문을 SQL로 바꿉니다. [Cortex Agents](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-agents)는 계획하고, 도구를 쓰고, 결과를 다시 살피는 과정을 반복합니다. 정형 데이터에는 semantic view를 바탕으로 SQL을 만들고, 문서는 Cortex Search로 찾습니다.

질문이 들어오면 에이전트는 업무 용어와 지표 정의를 확인하고 SQL을 만듭니다. 그 뒤 권한을 확인하고 Warehouse에서 실행해 답을 돌려줍니다.

에이전트가 SQL을 만든 다음부터는 1편에서 따라간 길과 크게 다르지 않고, 그 앞쪽이 바뀌었습니다. `production`이라는 테이블이 있다는 사실만으로는 부족하고, "생산량"이 불량을 포함하는지 같은 **의미**도 알려 줘야 합니다. 그래서 카탈로그는 이름과 권한뿐 아니라 업무 의미까지 다루는 쪽으로 넓어지고 있습니다.

2장과 3장의 변화도 여기에 이어집니다. 사람보다 자주 묻고 최신 상태를 확인하며 자기 상태도 저장해야 하는 에이전트가 늘면, 빠른 조회와 트랜잭션 처리가 모두 필요해집니다.

## 마무리

최근의 변화는 두 플랫폼의 차이를 조금씩 좁힙니다.

- **Iceberg:** Databricks는 카탈로그의 역할을 키우고 Snowflake는 저장 형식을 엽니다.
- **운영 데이터:** 둘 다 Postgres를 들여왔습니다. Databricks는 저장 계층을 함께 쓰고 Snowflake는 변경분을 복제합니다.
- **AI:** 카탈로그가 권한에 더해 업무 의미까지 다루게 됩니다.

그래서 새 기능을 볼 때 세 가지를 먼저 물어보려고 합니다. **데이터는 어디에 있는가, 현재 상태는 누가 정하는가, 계산은 어디서 하는가.** 이름이 바뀌어도 이 질문으로 구조를 따라갈 수 있습니다.

*공식 문서는 2026년 12월 31일에 확인했습니다. 여기서 다룬 기능은 변화가 빠르고 클라우드와 리전에 따라 지원 상태가 다를 수 있습니다.*

## 참고자료

- [Apache Iceberg: Table Spec](https://iceberg.apache.org/spec/)
- [Databricks: Catalog commits](https://docs.databricks.com/aws/en/delta/catalog-managed-commits)
- [Databricks: Access Databricks tables from Apache Iceberg clients](https://docs.databricks.com/aws/en/external-access/iceberg)
- [Snowflake: Storage for Apache Iceberg tables](https://docs.snowflake.com/en/user-guide/tables-iceberg-storage)
- [Snowflake: Snowflake Horizon Catalog](https://docs.snowflake.com/en/user-guide/snowflake-horizon)
- [Snowflake: Overview of Access Control](https://docs.snowflake.com/en/user-guide/security-access-control-overview)
- [Snowflake: Access Apache Iceberg tables with an external engine through Snowflake Horizon Catalog](https://docs.snowflake.com/en/user-guide/tables-iceberg-access-using-external-query-engine-snowflake-horizon)
- [Snowflake: Use a catalog-linked database for Apache Iceberg tables](https://docs.snowflake.com/en/user-guide/tables-iceberg-catalog-linked-database)
- [Databricks: What is Apache Iceberg in Databricks?](https://docs.databricks.com/aws/en/iceberg/)
- [Snowflake: Write support for externally managed Apache Iceberg tables](https://docs.snowflake.com/en/user-guide/tables-iceberg-externally-managed-writes)
- [Snowflake: Tutorial: Set up bidirectional access to Apache Iceberg tables in Databricks Unity Catalog](https://docs.snowflake.com/en/user-guide/tutorials/tables-iceberg-set-up-bidirectional-access-to-unity-catalog)
- [Databricks: Lakebase architecture](https://docs.databricks.com/aws/en/oltp/projects/architecture)
- [Databricks: LTAP architecture](https://docs.databricks.com/aws/en/oltp/projects/ltap-overview)
- [Snowflake: Snowflake Postgres](https://docs.snowflake.com/en/user-guide/snowflake-postgres/about)
- [Snowflake: Data mirroring](https://docs.snowflake.com/en/user-guide/snowflake-postgres/postgres-data-mirroring)
- [Snowflake: Oct 15, 2026: Data mirroring for Snowflake Postgres (GA)](https://docs.snowflake.com/en/release-notes/2026/other/2026-10-15-postgres-data-mirroring-ga)
- [Snowflake: Hybrid tables](https://docs.snowflake.com/en/user-guide/tables-hybrid)
- [Databricks: Lakehouse Real-Time](https://docs.databricks.com/aws/en/compute/sql-warehouse/real-time)
- [Snowflake: Snowflake interactive analytics](https://docs.snowflake.com/en/user-guide/interactive)
- [Databricks: SQL warehouse sizing, scaling, and queuing behavior](https://docs.databricks.com/aws/en/compute/sql-warehouse/warehouse-behavior)
- [Snowflake: Adaptive Compute](https://docs.snowflake.com/en/user-guide/warehouses-adaptive)
- [Databricks: Genie Agents](https://docs.databricks.com/aws/en/genie-agents/)
- [Snowflake: Cortex Agents](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-agents)
