---
title: "요즘 데이터 플랫폼을 비교해 보자."
date: 2026-12-21 20:00:00 +0900
categories: ["ETC"]
tags: [Databricks, Snowflake, Data Platform, AI]
description: "Databricks부터 IBM까지, 일곱 회사의 데이터 플랫폼이 어디까지 비슷해졌고 무엇이 다른지 비교해 봤다."
---

맨날 Databricks만 쓰다가 옆 동네 Snowflake를 보니, 여기서 되는 건 저기서도 웬만하면 되더라. 이 둘만 그런가 싶어 일곱 회사를 찾아봤다.

**다들 현업이 직접 데이터를 쓰기 쉽게 만드는 쪽으로 가고 있음.** 다만 AI한테 매출을 물어보는 것부터 실제 주문을 변경하는 것까지, 어디에 힘을 주는지는 꽤 달랐다.

## 일곱 회사, 어디서 출발해 어디까지 왔나

<div role="list" aria-label="일곱 회사의 출발점과 확장 방향" style="margin:1rem 0;line-height:1.45">
  <div role="listitem" style="display:flex;flex-wrap:wrap;align-items:center;gap:.2rem .8rem;padding:.65rem .85rem;margin:.35rem 0;background:rgba(127,139,164,.09);border-left:5px solid #ed553d;border-radius:0 .5rem .5rem 0;word-break:keep-all">
    <span style="flex:1 1 15rem"><strong>Databricks</strong> <small>· Spark</small></span>
    <span style="flex:2 1 19rem;font-size:.94em">분산처리에서 앱용 운영 DB까지</span>
  </div>
  <div role="listitem" style="display:flex;flex-wrap:wrap;align-items:center;gap:.2rem .8rem;padding:.65rem .85rem;margin:.35rem 0;background:rgba(127,139,164,.09);border-left:5px solid #219acd;border-radius:0 .5rem .5rem 0;word-break:keep-all">
    <span style="flex:1 1 15rem"><strong>Snowflake</strong> <small>· 클라우드 DW</small></span>
    <span style="flex:2 1 19rem;font-size:.94em">SQL로 정의한 지표를 AI 질의에 활용</span>
  </div>
  <div role="listitem" style="display:flex;flex-wrap:wrap;align-items:center;gap:.2rem .8rem;padding:.65rem .85rem;margin:.35rem 0;background:rgba(127,139,164,.09);border-left:5px solid #df9416;border-radius:0 .5rem .5rem 0;word-break:keep-all">
    <span style="flex:1 1 15rem"><strong>AWS</strong> <small>· 클라우드 인프라</small></span>
    <span style="flex:2 1 19rem;font-size:.94em">직접 만든 에이전트를 실행할 환경 제공</span>
  </div>
  <div role="listitem" style="display:flex;flex-wrap:wrap;align-items:center;gap:.2rem .8rem;padding:.65rem .85rem;margin:.35rem 0;background:rgba(127,139,164,.09);border-left:5px solid #7966d6;border-radius:0 .5rem .5rem 0;word-break:keep-all">
    <span style="flex:1 1 15rem"><strong>Google Cloud</strong> <small>· BigQuery</small></span>
    <span style="flex:2 1 19rem;font-size:.94em">분석하던 곳에서 데이터에 바로 질문</span>
  </div>
  <div role="listitem" style="display:flex;flex-wrap:wrap;align-items:center;gap:.2rem .8rem;padding:.65rem .85rem;margin:.35rem 0;background:rgba(127,139,164,.09);border-left:5px solid #12a274;border-radius:0 .5rem .5rem 0;word-break:keep-all">
    <span style="flex:1 1 15rem"><strong>Microsoft</strong> <small>· Power BI</small></span>
    <span style="flex:2 1 19rem;font-size:.94em">기존 보고서의 지표를 AI 답변에 활용</span>
  </div>
  <div role="listitem" style="display:flex;flex-wrap:wrap;align-items:center;gap:.2rem .8rem;padding:.65rem .85rem;margin:.35rem 0;background:rgba(127,139,164,.09);border-left:5px solid #818895;border-radius:0 .5rem .5rem 0;word-break:keep-all">
    <span style="flex:1 1 15rem"><strong>Palantir</strong> <small>· 현장 의사결정</small></span>
    <span style="flex:2 1 19rem;font-size:.94em">주문 조회부터 재배정 같은 업무 실행까지</span>
  </div>
  <div role="listitem" style="display:flex;flex-wrap:wrap;align-items:center;gap:.2rem .8rem;padding:.65rem .85rem;margin:.35rem 0;background:rgba(127,139,164,.09);border-left:5px solid #336bec;border-radius:0 .5rem .5rem 0;word-break:keep-all">
    <span style="flex:1 1 15rem"><strong>IBM</strong> <small>· 기업 시스템 통합</small></span>
    <span style="flex:2 1 19rem;font-size:.94em">여러 환경의 에이전트를 한곳에서 관리</span>
  </div>
</div>

*2026. 12. 21. 기준. 각 사의 대표 사례를 골라 정리한 개인적인 해석이라 부정확한 부분이 있을 수 있음.*

<details markdown="1">
<summary><strong>7개사 제품명과 공식 문서 보기</strong></summary>

| 회사 | 출발점 | 데이터 관리·연결 | 업무 지식과 AI | 눈에 띈 점 |
|---|---|---|---|---|
| **Databricks** | Spark 분산처리 | Unity Catalog, [Lakebase][8] | [Unity Ontology][9], Genie | 분석하던 플랫폼에서 앱이 쓸 운영 DB까지 제공 |
| **Snowflake** | 클라우드 DW | [Horizon Catalog][1], [Snowflake Postgres][5] | [Semantic Views][10], [CoWork][13] | SQL로 정의한 업무 지표를 현업의 AI 질의에 활용 |
| **AWS** | S3와 클라우드 인프라 | [S3 Tables][2], Glue Data Catalog | [AWS Context][11], [Bedrock AgentCore][14] | 회사가 직접 만든 에이전트를 실행할 환경까지 제공 |
| **Google Cloud** | BigQuery 분석 | [BigLake][3], BigQuery | [Knowledge Catalog][12], [대화형 분석][15] | BigQuery에서 데이터에 바로 질문 |
| **Microsoft** | SQL Server, Power BI | OneLake, [DB 미러링][7] | Fabric IQ, [Fabric data agent][16] | 기존 Power BI 모델을 AI 질의에도 활용 |
| **Palantir** | 현장 의사결정 | Foundry, Ontology | AIP, [Ontology MCP][17] | 데이터를 조회한 뒤 허용된 업무까지 실행 |
| **IBM** | 기업 시스템 통합 | [watsonx.data][4], Confluent | [watsonx Orchestrate][18], watsonx.governance | 여러 회사의 플랫폼에서 만든 에이전트를 한곳에서 관리 |

</details>

## ‘AI 에이전트 지원’이 다 같은 말일까?

물류팀에서 배송이 늦어지는 주문을 줄이고 싶다고 해보자.

| 궁금한 것 | 눈에 띈 사례 |
|---|---|
| 어느 센터에서 많이 늦어졌지? | [BigQuery에 질문][15] |
| 그 주문을 다른 센터로 넘길 수 있나? | [Palantir에서 허용된 작업 실행][17] |
| 직접 만든 에이전트는 어디서 돌리지? | [AWS AgentCore][14] |
| 팀마다 만든 에이전트를 한곳에서 보려면? | [IBM watsonx Orchestrate][18] |

## 내가 생각하는 셀프서비스

지난달 매출이 줄어서 대시보드를 열었다고 해보자. 지역별로는 볼 수 있는데, 내가 궁금한 건 신규 고객과 기존 고객 중 어느 쪽 매출이 줄었느냐다.

결국 데이터팀에 다시 물어봐야 한다. 대시보드는 이미 있는데 말이다.

내가 생각하는 셀프서비스는 이럴 때 **다음 질문도 직접 이어서 할 수 있는 환경**이다. 다만 신규 고객을 가입일로 나눌지 첫 구매일로 나눌지는 여전히 정해야 한다. 이걸 정하는 회의도 AI 덕에 좀 짧아지려나.

## 그럼 다 한곳에서 쓰게 될까?

나는 가급적 지금 쓰는 플랫폼 안에서 해결하는 편이다. 어디에 뭐가 있는지 한눈에 보이고 개발하기도 쉬우니까. 그런데 하나씩 따져보면 의견이 갈릴 만하다.

- **운영 DB** — 고가용성 구성에 따라 RDS를 따로 둘 수도 있음.
- **업무 자동화** — 연결할 서비스에 따라 n8n이 더 편할 수도 있음.
- **생성형 AI** — 비용에 거버넌스, 관리 부담까지 생각하면 ‘굳이 여기서?’ 싶기도 함.

지금은 서로 부족했던 부분을 채워 가는 시기 같다. 웬만한 기능이 다 갖춰지고 나면 다시 각자 잘하는 분야에서 차이가 벌어지지 않을까?

나부터도 AI가 서비스끼리 연결해 주고 하나를 바꿨을 때 어디까지 영향이 갈지 잘 짚어 준다면, 그때는 분야별로 마음에 드는 걸 골라 쓸 것 같다.

**요즘은 AI를 쓰려고 이것저것 한곳에 모으는데, 나중엔 그 AI 덕분에 굳이 모으지 않아도 될지 모르겠다.**

---

## 비고. 더 궁금하면 펼쳐 보기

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
<summary><strong>④ 같은 테이블을 읽으면 권한도 따라올까?</strong></summary>

[Apache Iceberg][0]를 지원하는 곳도 많아졌다. Snowflake의 [외부 엔진 연동][1], AWS의 [S3 Tables][2], Google Cloud의 [BigLake][3]가 대표적이다.

운영자 입장에서는 “다른 엔진에서도 읽을 수 있습니다”라는 말을 들으면 한 가지가 더 궁금하다. 기존에 가려 둔 고객 전화번호가 거기서도 가려질까? 테이블을 읽고 쓸 수 있는 범위와 접근 경로별로 적용되는 권한 정책은 각각 확인해야 한다.

</details>

<details markdown="1">
<summary><strong>⑤ 인수·합병으로 보는 사업 확장</strong></summary>

- [Fivetran과 dbt Labs][19] — 데이터 수집과 변환 도구를 만들던 두 회사가 합병함.
- [IBM과 Confluent][20] — IBM이 실시간 데이터 스트리밍 기업 Confluent를 인수함.
- [AWS와 DuckLabs][21] — AWS가 DuckDB 개발사 인수 계약을 발표함.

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
