---
title: "요즘 데이터 플랫폼을 비교해 보자."
date: 2026-12-21 20:00:00 +0900
categories: ["ETC"]
tags: [Databricks, Snowflake, Data Platform, AI]
description: "Databricks부터 IBM까지, 일곱 회사의 데이터 플랫폼이 어디까지 비슷해졌고 무엇이 다른지 비교해 봤다."
---

*Databricks부터 IBM까지, 2026년 데이터 플랫폼 동향 정리*

(개인 의견이 섞인 대략적인 정리라 부정확한 내용이 있을 수 있음.)

## 먼저 요약하자면

- 요즘 데이터 플랫폼을 보면 여기서 되는 기능은 저기서도 웬만하면 됨.
- 주로 쓰는 데이터브릭스랑 옆 동네 스노우플레이크도 기능 목록만 보면 거의 도긴개긴임.
- 내친김에 다른 회사들도 찾아봄. 현업이 직접 데이터를 찾아 쓰게 하려는 건 비슷한데, 어디까지 해 주는지는 꽤 다름.
- 요즘은 한곳에 다 모으는 추세지만, 나중엔 AI 덕분에 다시 분야별로 잘하는 걸 골라 쓰게 될지도?

## 들어가며

업무상 Databricks를 주로 쓴다. 새 기능이 나올 때마다 ‘이제 이것도 여기서 되네’ 하다가 문득 옆 동네는 요즘 뭘 하고 있나 궁금해졌다.

예전엔 Databricks 하면 Spark가, Snowflake 하면 클라우드 DW가 먼저 떠올랐다.

그런데 요즘은 [Databricks][24]에서도 [Snowflake][25]에서도 관리형 Iceberg 테이블을 만들고 데이터를 쓸 수 있다. AI한테 “지난달 신규 고객 매출이 얼마야?” 하고 물어보는 것도 둘 다 된다.

재밌는 건 그다음이다. 지난달에 가입하고 이번 달에 처음 주문한 사람은 어느 달 신규 고객으로 쳐야 할까?

회사마다 기준이 다를 텐데, 그 기준을 미리 정해 두고 AI도 참고할 수 있게 하는 기능까지 닮았다. 둘 다 이름에 온톨로지가 들어간다. Databricks는 [Unity Ontology][9], Snowflake는 [Business Ontology](https://docs.snowflake.com/en/user-guide/snowflake-horizon/business-ontology)(공개 프리뷰).

**이 둘이 유독 닮아가는 걸까? 다른 회사들도 다 이쪽으로 가고 있는 걸까?**

## 1. 일곱 회사를 한 표에 모아 봄

2026년 12월 21일 기준. 각 회사의 공개 자료에서 눈에 띈 기능을 골랐다. 마지막 열은 내가 읽고 느낀 차이점이다.

| 회사 | 출발점 | 데이터 관리·연결 | 업무 지식과 AI | 눈에 띈 점 |
|---|---|---|---|---|
| **Databricks** | Spark 분산처리 | Unity Catalog, [Lakebase][8] | [Unity Ontology][9], Genie | 분석하던 플랫폼에서 앱이 쓸 운영 DB까지 제공 |
| **Snowflake** | 클라우드 DW | [Horizon Catalog][1], [Snowflake Postgres][5] | [Semantic Views][10], [CoWork][13] | SQL로 정의한 업무 지표를 현업의 AI 질의에 활용 |
| **AWS** | S3와 클라우드 인프라 | [S3 Tables][2], Glue Data Catalog | [AWS Context][11], [Bedrock AgentCore][14] | 회사가 직접 만든 에이전트를 실행할 환경까지 제공 |
| **Google Cloud** | BigQuery 분석 | [BigLake][3], BigQuery | [Knowledge Catalog][12], [대화형 분석][15] | BigQuery에서 데이터에 바로 질문 |
| **Microsoft** | SQL Server, Power BI | OneLake, [DB 미러링][7] | Fabric IQ, [Fabric data agent][16] | 기존 Power BI 모델을 AI 질의에도 활용 |
| **Palantir** | 현장 의사결정 | Foundry, Ontology | AIP, [Ontology MCP][17] | 데이터를 조회한 뒤 허용된 업무까지 실행 |
| **IBM** | 기업 시스템 통합 | [watsonx.data][4], Confluent | [watsonx Orchestrate][18], watsonx.governance | 여러 회사의 플랫폼에서 만든 에이전트를 한곳에서 관리 |

Databricks와 Snowflake는 이제 파는 제품의 종류까지 꽤 겹친다. 반면 일곱 회사를 놓고 보면 ‘AI 에이전트를 지원한다’는 말 하나에도 꽤 다른 일이 담겨 있다.

## 2. 비슷해 보이는데 뭐가 다를까?

### 같은 ‘에이전트 지원’도 하는 일이 다름

예를 들어 물류팀에서 배송 지연을 줄이려고 한다고 해보자.

- **Databricks·Snowflake·Google Cloud·Microsoft** — “이번 주에 어느 센터에서 배송이 많이 늦어졌지?” 각자 관리하는 데이터를 자연어로 분석할 수 있음.
- **Palantir** — 지연이 예상되는 주문을 다른 센터로 넘기는 작업까지 연결할 수 있음. 재배정 절차와 실행 권한은 미리 설정해야 함.
- **AWS** — 이런 일을 하는 에이전트를 직접 개발했다면 AgentCore에서 실행할 수 있음.
- **IBM** — 팀마다 다른 환경에서 에이전트를 만들었다면 Orchestrate로 찾아서 관리할 수 있음.

같은 회사가 여러 역할을 맡을 수도 있다. 위 사례에서 현업이 바로 쓸 기능을 찾는 사람과 에이전트를 직접 만들어 운영할 사람이 눈여겨볼 제품은 다를 것 같다.

### AI한테 매출을 물어보려면 일단 매출부터 정해야 함

“지난달 매출이 얼마야?”라고 물어보면 SQL은 AI가 짜 줄 수 있다. 그런데 지난달에 주문하고 이번 달에 반품한 건 어느 달 매출에서 빼야 할까?

- Databricks의 Metric Views와 Snowflake의 Semantic Views에는 매출 같은 지표의 계산 기준을 정의해 둘 수 있음.
- AWS Context와 Google Cloud의 Knowledge Catalog는 업무 용어와 규칙을 데이터에 연결함.
- Microsoft와 Palantir는 주문, 고객, 물류센터 같은 업무 대상과 그 관계까지 표현함.

이런 기능이 좋아지면 매출 정의 회의도 좀 짧아질까? 여러 조직이 모이면 각자 쓰는 기준에 다 이유가 있어서, 전사 보고에 어느 숫자를 쓸지 정하는 데 한참 걸리던 기억이 난다.

### 분석 플랫폼이 운영 DB까지 제공함

이번에 제일 의외였던 건 Databricks와 Snowflake가 둘 다 PostgreSQL을 제공한다는 점이었다. 주문을 분석하던 곳에서 주문을 받는 앱의 DB까지 쓸 수 있게 된 셈이다.

- **Databricks** — [Lakehouse//RT][8]로 Lakebase에 들어온 주문을 직접 분석할 수 있음. AWS 기준 Beta.
- **Snowflake** — [미러링][5]을 켜면 주문 데이터의 분석용 사본을 자동으로 갱신해 줌. 2026년 10월 정식 출시.
- **AWS·Microsoft** — [Aurora PostgreSQL에서 S3 Tables로][6], [HorizonDB에서 OneLake로][7] 복제하는 기능을 각각 제공함. 두 사례 모두 Preview.

내가 주목한 건 주문 데이터를 분석 환경에 옮기는 파이프라인을 직접 개발하고 관리할 일이 줄어든다는 점이다. 실제로 도입한다면 방금 들어온 주문이 분석 화면에 언제 보이는지부터 확인할 것 같다.

### 다른 엔진에서 읽을 수 있어도 권한은 따로 확인해야 함

[Apache Iceberg][0]를 지원하는 곳도 많아졌다. Snowflake의 [외부 엔진 연동][1], AWS의 [S3 Tables][2], Google Cloud의 [BigLake][3]가 대표적이다.

운영자 입장에서는 “다른 엔진에서도 읽을 수 있습니다”라는 말을 들으면 한 가지가 더 궁금하다. 기존에 가려 둔 고객 전화번호가 거기서도 가려질까? 테이블을 읽고 쓸 수 있는 범위와 접근 경로별로 적용되는 권한 정책은 각각 확인해야 한다.

### 인수·합병으로 사업 영역도 넓어짐

- [Fivetran과 dbt Labs][19] — 데이터 수집과 변환 도구를 만들던 두 회사가 합병함.
- [IBM과 Confluent][20] — IBM이 실시간 데이터 스트리밍 기업 Confluent를 인수함.
- [AWS와 DuckLabs][21] — AWS가 DuckDB 개발사 인수 계약을 발표함.

## 3. 왜 다들 비슷한 방향으로 가고 있을까?

찾아보다 보니 예전부터 데이터 쪽에서 참 많이 하던 얘기가 떠올랐다. 셀프서비스다.

지난달 매출이 줄어서 대시보드를 열었다고 해보자. 지역별로는 볼 수 있는데 마침 궁금했던 건 신규 고객과 기존 고객 중 어느 쪽 매출이 줄었느냐다.

결국 데이터팀에 다시 물어봐야 한다. 대시보드는 이미 있는데 말이다.

내가 생각하는 셀프서비스는 이럴 때 다음 질문도 직접 이어서 할 수 있는 환경이다. 뭘 더 봐야 할지는 그 일을 하는 사람이 더 잘 아는 경우가 많다.

한곳에 기능이 모이는 게 반가운 이유는 입장마다 조금씩 다를 것 같다.

- **현업** — 질문이 하나 더 생길 때마다 데이터팀에 요청하고 기다릴 일이 줄어듦.
- **운영하는 사람** — 새 서비스마다 네트워크를 연결하고 권한을 따로 관리하는 수고를 덜 수 있음.
- **플랫폼을 파는 회사** — 고객이 다른 제품을 알아보기 전에 일단 자사 기능부터 써볼 가능성이 높음.

## 4. 그럼 다 한곳에서 쓰게 될까?

나는 가급적 지금 쓰는 플랫폼 안에서 해결하는 편이다. 어디에 뭐가 있는지 한눈에 보이고 개발하기도 쉬웠으면 좋겠다. 일단 쓰기 편해야 사람들도 자주 쓴다.

그런데 막상 하나씩 따져 보니 이건 의견이 꽤 갈릴 수 있겠더라.

- 운영 DB는 고가용성을 어떻게 구성할지에 따라 RDS를 따로 두는 게 나을 수도 있음.
- 업무 자동화는 연동할 서비스에 따라 n8n으로 만드는 게 더 편할 수도 있음.
- 생성형 AI는 비용에 거버넌스, 관리 부담까지 생각하면 ‘굳이 여기서 제공해야 하나?’ 싶기도 함.

## 5. 그래서 다들 같은 방향으로 가고 있을까?

처음 궁금했던 질문으로 돌아가 보면, 지금은 꽤 비슷한 방향으로 가고 있다고 생각한다. 데이터가 필요한 사람이 직접 찾아보고 그다음 일까지 처리할 수 있게 해 주려는 점에서 그렇다.

다만 어디에 힘을 주는지는 여전히 좀 다르다. 같은 주문 데이터라도 누군가는 분석하기 쉽게 만드는 데서 출발했고, 누군가는 그 주문을 어느 물류센터로 보낼지 결정하는 일에서 출발했다. 지금은 서로 부족했던 부분을 채워 가는 중이고, 웬만한 기능이 다 갖춰지면 다시 각자 잘하던 분야에서 차이가 벌어지지 않을까 싶다.

쓰다 보니 내가 한곳에 모아 쓰고 싶은 이유도 결국 여러 서비스를 연결하고, 하나를 고칠 때마다 어디까지 영향이 갈지 확인하는 게 번거로워서인 것 같다.

아직은 AI한테 그 일까지 다 맡기긴 어려워 보인다. 그런데 나중에 AI가 그걸 잘하게 되면 어떨까? 그때는 나도 분야별로 제일 마음에 드는 제품을 골라 쓸 것 같다.

요즘은 AI를 쓰기 편하게 하려고 이것저것 한곳에 모으고 있는데, 나중에는 그 AI 덕분에 굳이 한곳에 모으지 않아도 될지 모르겠다.

---

## 비고. 조금 더 궁금하면 펼쳐 보기

같은 주문을 두고 세 가지 질문을 해봤다. 아래는 각 회사의 공식 문서에 나온 기능을 주문 업무에 대입해 본 예시다. 그림을 누르면 원문으로 이동한다.

<details markdown="1">
<summary><strong>① 방금 들어온 주문은 언제 분석할 수 있을까?</strong> · Databricks, Snowflake, AWS</summary>

주문 앱에서 결제가 끝났다. 분석팀이 그 주문을 보려면 어떤 과정이 필요할까?

| 비교할 부분 | Databricks | Snowflake | AWS |
|---|---|---|---|
| 앱이 주문을 기록하는 곳 | Lakebase | Snowflake Postgres | Aurora PostgreSQL |
| 여기서 고른 연결 방식 | [Lakehouse//RT][8] | [Data Mirroring][5] | [S3 Tables 통합][6] |
| 분석 쪽에서 읽는 대상 | 같은 논리적 데이터의 현재 상태 | Snowflake에 복제된 테이블 | S3 Tables의 Iceberg 테이블 |
| 운영 시 확인할 것 | 사용 환경에서 직접 분석 기능을 쓸 수 있는지 | 최신 주문까지 미러링됐는지 | 첫 동기화가 끝났는지, 이후 변경분이 반영됐는지 |
| 해당 기능의 공개 단계 | Beta · AWS 기준 | GA | Preview |

**Databricks에서 눈여겨볼 부분은 그림 아래쪽의 저장소다.**

[![Databricks LTAP 구조. Lakebase와 분석 엔진이 하나의 논리적 데이터 사본을 공유하는 모습](https://docs.databricks.com/aws/en/assets/images/ltap-governance-7339da8b6d08b2a5225cae86833cae0d.png)][8]

*출처 · [Databricks, LTAP architecture][8]*

주문 앱은 PostgreSQL 방식으로, 분석 엔진은 컬럼 단위로 데이터를 읽는다. 두 작업이 같은 논리적 데이터를 공유한다는 설명이다. 분석 쿼리를 주문 앱과 같은 DB 인스턴스에서 돌린다는 뜻은 아니다.

**AWS 그림에서는 Aurora에서 S3 Tables로 가는 화살표를 보면 된다.**

[![Aurora PostgreSQL의 초기 동기화와 변경 데이터 캡처를 거쳐 S3 Tables를 분석하는 과정](https://docs.aws.amazon.com/images/AmazonRDS/latest/AuroraUserGuide/images/aurora-postgresql-s3-tables-integration.png)][6]

*출처 · [AWS, Aurora PostgreSQL integration with Amazon S3 Tables][6]*

처음에는 대상 데이터를 한 번 옮기고 이후에는 바뀐 부분을 반영한다. Snowflake의 미러링도 분석용 사본을 갱신하는 방식이다. 이때 주문이 늦게 보인다면 원본에 기록된 시점과 복제본에 반영된 시점을 나눠 확인할 수 있다.

세 회사 모두 여러 연결 방식을 제공한다. 여기서는 위에 적은 기능끼리만 비교했다.

</details>

<details markdown="1">
<summary><strong>② “지난달 신규 고객 매출”에서 신규 고객은 누가 정할까?</strong> · Snowflake, Google Cloud, Microsoft, Databricks</summary>

11월에 가입하고 12월에 처음 주문한 사람이 있다. 이 사람의 12월 주문은 신규 고객 매출에 들어갈까? 가입일 기준이면 빠지고 첫 구매일 기준이면 들어간다.

| 플랫폼 | 기준을 정해 두는 곳 | 이 사례라면 살펴볼 부분 |
|---|---|---|
| Snowflake | [Semantic Views][10] | 고객과 주문의 관계, 첫 구매일과 매출 계산식을 어떻게 정의했는지 |
| Google Cloud | [BigQuery 데이터 에이전트][15] | ‘신규’라는 용어와 예시 쿼리를 어떻게 제공했는지. 테이블에 바로 질문할 때와 어떤 차이가 있는지 |
| Microsoft | [Power BI 시맨틱 모델과 Fabric data agent][16] | 기존 보고서의 측정값을 질문에도 활용하는지. 모델에 보낸 DAX 쿼리가 어떤 기준을 참조하는지 |
| Databricks | [Unity Ontology와 Metric Views][9] | 신규 고객 구분 기준과 매출 지표를 여러 분석에서 재사용할 수 있게 정의했는지 |

[![Snowflake의 실제 테이블과 분석 도구 사이에서 업무 의미를 제공하는 Semantic Views 구조](https://docs.snowflake.com/static/images/semantic-views-diagram.png)][10]

*출처 · [Snowflake, Overview of semantic views][10]*

그림 가운데 있는 Semantic View에 주목하면 된다. 테이블을 쓰는 사람마다 고객과 주문을 어떻게 연결할지 매번 새로 정하는 대신, 미리 정의한 관계와 지표를 가져다 쓴다.

나라면 위 고객의 주문 한 건을 넣고 기존 대시보드와 AI 답변에서 같은 쪽으로 집계되는지부터 확인해 볼 것 같다.

</details>

<details markdown="1">
<summary><strong>③ 배송이 늦어진 주문을 찾았다. 다른 센터로 넘길 수도 있을까?</strong> · Palantir, AWS, IBM</summary>

세 회사의 문서에서 같은 ‘에이전트’라는 단어를 보고도 떠오른 질문이 달랐다.

| 궁금한 점 | 공식 자료 | 주문 재배정에 대입하면 |
|---|---|---|
| 어떤 업무를 실행하게 할까? | Palantir [Ontology MCP][17] | 재배정 Action을 만들어 도구로 노출하고, 요청자의 권한과 앱의 제한 범위 안에서 실행 |
| 직접 만든 에이전트는 어디에서 돌릴까? | AWS [AgentCore Runtime][14] | 주문 조회와 재배정 API를 호출하도록 만든 에이전트나 도구를 배포하고 실행 |
| 이미 여러 팀이 따로 만들었다면? | IBM [watsonx Orchestrate 구성도](https://cloud.ibm.com/docs/pattern-agentic-platform?topic=pattern-agentic-platform-agentic-ai-workflow) | 주문 조회 담당과 재배정 담당을 나눠 두고 요청에 따라 필요한 에이전트와 도구를 연결 |

IBM 원문에서는 *Multi-Agent Architecture with IBM watsonx Orchestrate* 그림을 보면 된다. 사용자의 요청이 들어오는 곳부터 에이전트가 외부 시스템을 호출하는 곳까지 따라가 보기 좋다.

실제 업무에 쓴다면 주문 조회 권한만 있는 사람이 “그럼 옆 센터로 넘겨줘”라고 했을 때 변경이 차단되는지, 요청자와 처리 결과를 나중에 확인할 수 있는지가 궁금하다.

</details>

<details markdown="1">
<summary><strong>④ Iceberg를 지원한다는 말은 어디까지 같은 의미일까?</strong> · 7개 플랫폼 비교</summary>

Snowflake가 [Iceberg v3를 정식 지원][23]한다는 소식을 보고 궁금해졌다. 그럼 다른 회사의 엔진으로도 같은 테이블을 읽고 수정할 수 있을까? 가려 둔 고객 전화번호는 거기서도 가려질까?

확인할 게 세 가지였다. **테이블 포맷 버전, 외부 엔진이 할 수 있는 작업, 권한을 적용하는 경로.**

#### 외부 엔진에서 주문 테이블에 새 행을 추가한다면?

2026년 12월 21일 기준. 각 사 공식 문서에서 대표 경로를 하나씩 골랐다. 버전은 해당 경로에서 문서로 확인한 범위만 적었다. ‘미확인’은 미지원이라는 뜻이 아니다. 아래 읽기·쓰기는 호환되는 클라이언트와 필요한 권한을 갖춘 경우다. v3의 모든 기능을 모든 엔진에서 쓸 수 있다는 뜻은 아니다.

| 플랫폼 | Iceberg 버전 | 외부 엔진에서 읽기·쓰기 |
|---|---|---|
| Databricks | [v2·v3][22] | [Unity Catalog REST][24]에서 관리형 Iceberg는 읽기·쓰기 가능. 외부 카탈로그에서 가져온 Foreign Iceberg와 Iceberg 읽기를 켠 Delta는 읽기만 가능 |
| Snowflake | [v2·v3][23]. v3는 2026년 5월 GA | [Horizon REST][25]에서 Snowflake 관리형 Iceberg v2·v3 모두 읽기·쓰기 가능 |
| AWS | [S3 Tables v2·v3][26]. v3의 삭제 벡터, 행 계보, VARIANT 등 지원 | [S3 Tables REST][27]로 테이블 생성·조회·갱신 가능. 사용하는 엔진의 v3 기능 지원도 확인해야 함 |
| Google Cloud | [Lakehouse 런타임 카탈로그][28] 기준 v2는 GA, v3는 Preview | [Iceberg REST][29]로 읽기·쓰기 가능. 카탈로그의 인증 방식에 따라 필요한 저장소 권한이 달라짐 |
| Microsoft Fabric | [OneLake 예제][34]는 v2. 네이티브 v3 지원 범위는 미확인 | [OneLake REST][33]에서 네이티브 Iceberg는 생성·조회·커밋 가능. Delta를 Iceberg로 보이게 한 테이블과 바로 가기에는 이 경로로 커밋 불가 |
| Palantir | [Foundry에서 v2·v3 읽기·쓰기][36] 지원 | [외부 클라이언트][37]에서 REST로 조회 가능. 쓰기는 클라이언트의 포맷 지원과 [테이블 쓰기 권한][38]을 별도로 확인 |
| IBM | [watsonx.data SaaS의 Presto][39]에서 v3 기본값·행 계보 기능 확인 | [메타데이터 서비스][40]가 REST 명세 일부를 구현함. [IBM 커뮤니티 예제][41]에서 외부 Spark로 테이블 생성·INSERT 확인. 이 예제만으로 v3 쓰기까지 확인되지는 않음 |

예를 들어 Databricks에서 같은 주문 테이블을 Delta와 Iceberg 양쪽에서 읽을 수 있게 해 뒀다고 하자. 외부 Spark에서 Iceberg로 조회가 잘돼도 그 경로로 새 주문을 넣을 수는 없다. **원본이 관리형 Iceberg인지, Iceberg로도 읽히는 Delta인지**에 따라 답이 달라진다.

Microsoft도 비슷하다. OneLake에서 똑같이 Iceberg로 보여도 원본이 Delta라면 위 경로로는 주문을 추가할 수 없다. 참고로 [Azure Databricks][35]는 위 표의 Databricks처럼 Unity Catalog를 쓰므로 Fabric의 OneLake와 구분해서 보면 된다.

#### 기존에 가려 둔 전화번호는 어떻게 될까?

- **Databricks** — [Unity Catalog의 행 필터·컬럼 마스크][24]가 걸린 테이블은 외부 클라이언트의 교차 엔진 접근 제어 지원 버전과 설정을 확인해야 함.
- **Snowflake** — [Snowflake Spark Connector를 쓰는 경로][30]에서는 행 접근 정책과 마스킹 정책을 적용할 수 있음. 일반 REST 연결도 같은 조건이라고 가정하면 안 됨.
- **AWS** — [Glue Data Catalog와 Lake Formation을 연동한 경로][31]에서 행·열 단위 접근 제어를 지원함. 특정 열을 못 읽게 하는 것과 전화번호 일부만 가려 보여주는 건 구분해야 함.
- **Google Cloud** — [BigQuery 권한 문서][32]에 따르면 보호된 테이블의 원본을 볼 권한이 없는 사용자가 REST 카탈로그에 저장소 임시 자격 증명을 요청하면 발급이 거절될 수 있음(403). [REST 설정 문서][29]에는 세부 권한 제어가 미지원으로 기재돼 있어 외부 엔진에서 마스킹 결과까지 받을 수 있다고 보긴 어려움.
- **Microsoft Fabric** — [OneLake 문서][33]는 OneLake 보안 정책을 적용해 행을 조회할 때 별도의 Table Read API를 안내함. Iceberg 메타데이터 조회와 구분해야 함.
- **Palantir** — [Foundry의 읽기·쓰기 권한][38]과 외부 엔진에서 전화번호를 가려 주는지는 별개임. 외부 조회 시 마스킹 적용 범위는 미확인.
- **IBM** — [외부 Spark 연동 예제][41]는 테이블 생성과 입력을 보여 줌. Presto에서 적용한 마스킹이 외부 Spark에도 적용되는지는 이 예제로 확인하기 어려움.

내가 확인한다면 관리자 계정 대신 전화번호를 볼 수 없는 사용자로 같은 주문을 두 엔진에서 조회해 볼 것 같다. **값이 가려지는지, 조회가 막히는지, 혹시 원문이 보이는지**까지 봐야 하니까.

</details>

[0]: https://iceberg.apache.org/spec/
[1]: https://docs.snowflake.com/ko/en/release-notes/2026/other/2026-02-06-tables-iceberg-query-using-external-query-engine-snowflake-horizon-ga
[2]: https://aws.amazon.com/s3/features/tables/
[3]: https://cloud.google.com/blog/products/data-analytics/the-future-of-data-lakehouse-for-the-agentic-era
[4]: https://www.ibm.com/products/watsonx-data
[5]: https://docs.snowflake.com/en/release-notes/2026/other/2026-10-15-postgres-data-mirroring-ga
[6]: https://docs.aws.amazon.com/us_en/AmazonRDS/latest/AuroraUserGuide/s3tables-integration.html
[7]: https://learn.microsoft.com/en-gb/fabric/database/horizondb/mirroring-overview
[8]: https://docs.databricks.com/aws/en/oltp/projects/ltap-overview
[9]: https://docs.databricks.com/gcp/en/unity-ontology/
[10]: https://docs.snowflake.com/en/user-guide/views-semantic/overview
[11]: https://docs.aws.amazon.com/context/latest/userguide/what-is-service.html
[12]: https://docs.cloud.google.com/knowledge-catalog/docs/about-context
[13]: https://docs.snowflake.com/en/user-guide/snowflake-cortex/snowflake-cowork
[14]: https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agents-tools-runtime.html
[15]: https://docs.cloud.google.com/bigquery/docs/conversational-analytics
[16]: https://learn.microsoft.com/en-us/fabric/data-science/concept-data-agent
[17]: https://www.palantir.com/docs/foundry/ontology-mcp/overview
[18]: https://developer.watson-orchestrate.ibm.com/release/release
[19]: https://www.fivetran.com/press/fivetran-dbt-labs-complete-merger-to-create-the-data-infrastructure-for-trusted-ai-agents
[20]: https://newsroom.ibm.com/2026-03-17-ibm-completes-acquisition-of-confluent,-making-real-time-data-the-engine-of-enterprise-ai-and-agents
[21]: https://www.aboutamazon.com/news/company-news/aws-ducklabs
[22]: https://docs.databricks.com/aws/en/iceberg/iceberg-v3
[23]: https://docs.snowflake.com/en/release-notes/2026/other/2026-05-07-iceberg-v3-ga
[24]: https://docs.databricks.com/aws/en/external-access/iceberg
[25]: https://docs.snowflake.com/en/user-guide/tables-iceberg-access-using-external-query-engine-snowflake-horizon
[26]: https://docs.aws.amazon.com/AmazonS3/latest/userguide/working-with-apache-iceberg-v3.html
[27]: https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-tables-integrating-open-source.html
[28]: https://docs.cloud.google.com/lakehouse/docs/about-iceberg-rest-catalog-endpoint
[29]: https://docs.cloud.google.com/lakehouse/docs/set-up-lakehouse-iceberg-rest-catalog
[30]: https://docs.snowflake.com/en/user-guide/tables-iceberg-query-using-external-query-engine-snowflake-horizon-enforce-access-policies
[31]: https://docs.aws.amazon.com/lake-formation/latest/dg/create-s3-tables-catalog.html
[32]: https://docs.cloud.google.com/lakehouse/docs/fine-grained-access-control
[33]: https://learn.microsoft.com/en-us/fabric/onelake/table-apis/iceberg-table-apis-overview
[34]: https://learn.microsoft.com/en-us/fabric/onelake/table-apis/iceberg-table-apis-get-started
[35]: https://learn.microsoft.com/en-us/azure/databricks/external-access/iceberg
[36]: https://www.palantir.com/docs/foundry/iceberg/versions
[37]: https://www.palantir.com/docs/foundry/iceberg/overview
[38]: https://www.palantir.com/docs/foundry/iceberg/permissions
[39]: https://www.ibm.com/docs/en/watsonxdata/saas?topic=overview-whats-new-in-watsonxdata
[40]: https://www.ibm.com/docs/en/watsonxdata/saas?topic=components-metadata-service
[41]: https://community.ibm.com/community/user/blogs/hemant-marve/2025/05/19/connecting-apache-spark-to-watsonxdata-using-the-i
