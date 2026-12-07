---
layout: post
title: "서버리스에서 내부 서비스까지 — NLB, Proxy, ALB, Lambda를 거쳐 PNG를 만나기까지"
subtitle: "Databricks Serverless의 내부망 연결 구조를 세 번 바꾸며 고민한 확장성과 운영 부담"
description: "Databricks Serverless에서 내부 서비스를 호출하기 위해 NCC·PrivateLink·NLB로 시작해 Proxy, ALB Host rule, Lambda target 동기화로 구조를 바꿔 간 과정과, 새로 나온 Private Network Gateway를 검토한 내용을 정리했습니다."
date: 2026-12-07 12:00:00 +0900
categories: ["실무 사례"]
tags: [Databricks, Serverless, AWS, PrivateLink, NLB, ALB, Lambda, Networking]
comments: true
---

> 이 글의 서비스, 주소, 구성은 특정 회사와 환경을 식별할 수 없도록 일반화했습니다. 사내망으로 이어지는 연결은 개발 환경에서 시험용으로 구성했고, 검토를 받은 뒤 제거했습니다.

## 요약

- Databricks Serverless는 컴퓨팅을 직접 관리하지 않아도 되지만, 내 VPC 밖에서 실행되므로 내부 서비스까지 가는 길은 따로 만들어야 합니다.
- 처음에는 NCC·PrivateLink·NLB로 연결했습니다. 서비스를 추가하려고 하자 포트가 겹쳐서 확장하기 어렵다는 것을 알게 됐습니다.
- Host로 요청을 나누는 Proxy를 EKS에 올렸지만, 다른 사람이 이어받아 개발·배포하기 어려운 구조였습니다.
- ALB Host rule로 바꾸자 도메인 기준으로 운영할 수 있었습니다. 대신 목적지 IP가 바뀌는 것을 감지하지 못해서 Lambda로 target 동기화를 만들었습니다.
- 그 사이 Databricks에서 Private Network Gateway(PNG)가 Private Preview로 나왔습니다. 신청은 했지만, 도입하기 전에 보안 검토부터 받기로 했습니다.

## 들어가며

새 분석 환경을 만들 때는 사용자가 아직 적었고 클러스터를 직접 운영하는 부담도 줄이고 싶어서 Databricks Serverless를 선택했습니다.

컴퓨팅 관리는 줄었지만 분석 작업이 호출해야 하는 내부 서비스는 그대로 남아 있었습니다. Serverless compute는 Databricks가 관리하는 영역에서 실행되기 때문에, 기존 VPC에서 쓰던 경로를 그대로 쓸 수 있다고 가정할 수 없었습니다. 그래서 Serverless에서 내부 서비스로 **나가는** 연결을 새로 만들어야 했습니다.

이 글은 그 연결 구조를 세 번 바꾸고 새로 나온 선택지까지 검토한 기록입니다. 단계마다 무엇을 해결했고 어떤 문제가 새로 생겼는지를 순서대로 적었습니다.

| 단계 | 해결한 것 | 새로 생긴 문제 |
|---|---|---|
| 1. NCC + NLB | Serverless에서 내부 서비스 첫 연결 | 서비스를 추가하자 포트가 겹침 |
| 2. Proxy(EKS) | 한 포트에서 Host로 분기 | 다른 사람이 이어받아 운영하기 어려움 |
| 3. ALB Host rule | 도메인 기준으로 직관적인 운영 | 목적지 IP 변경을 감지하지 못함 |
| 4. Lambda 동기화 | IP 변경을 따라 target 갱신 | 직접 관리하는 구성 요소가 늘어남 |
| 5. PNG 검토 | 리소스마다 설정하지 않고 VPC가 닿는 곳까지 연결 | Preview 단계, 연결 범위가 넓어 보안 검토가 먼저 |

## 1) NCC + PrivateLink + NLB: 첫 연결

### NCC는 Serverless의 나가는 연결을 정의합니다

**NCC(Network Connectivity Configuration)**는 Databricks 계정 수준에서 관리하는 리전별 네트워크 설정입니다. NCC에 **private endpoint rule**을 추가하면 Serverless가 PrivateLink로 고객 VPC의 서비스에 접근할 수 있습니다. 같은 리전의 여러 워크스페이스에 하나의 NCC를 연결할 수 있습니다. [Databricks Private Link 개념](https://docs.databricks.com/aws/en/security/network/concepts/privatelink-concepts)

첫 구성은 다음과 같았습니다.

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/serverless-internal-network-case/fig1-ncc-nlb-port.png' | relative_url }}" alt="NCC, PrivateLink, NLB로 사내 웹 서비스에 연결하는 구조와 포트 충돌" width="1460" height="520">
  <figcaption>그림 1. NCC의 private endpoint rule로 PrivateLink를 열고, internal NLB가 IP target으로 요청을 넘깁니다. NLB는 포트로만 분기하므로 같은 포트를 쓰는 두 번째 서비스는 붙일 수 없습니다. 서비스와 포트는 가상 표기입니다.</figcaption>
</figure>

| 구성 요소 | 역할 |
|---|---|
| NCC | Serverless의 연결 설정을 관리하고 워크스페이스에 적용 |
| Private endpoint rule | 연결할 endpoint service와 호출할 도메인 지정 |
| VPC endpoint service | PrivateLink로 제공할 서비스의 접점 |
| internal NLB | 들어온 요청을 listener 포트별 target group으로 전달 |

설정 흐름은 NCC 생성, private endpoint rule 추가, AWS에서 연결 요청 승인, 워크스페이스에 NCC 연결 순서입니다. rule 상태가 `ESTABLISHED`가 되면 설정이 성립한 것입니다. 하지만 완료 기준은 Serverless 작업에서 실제로 요청을 보내 응답을 받는 것으로 잡았습니다. 내부 VPC에 있는 API를 연결해 개발·운영 환경에서 HTTP 200을 확인했습니다. [Databricks 구성 가이드](https://docs.databricks.com/aws/en/security/network/serverless-network-security/pl-to-internal-network)

이 구조를 고른 기준은 비용이었습니다. 당시 사용자는 적었고 호출도 간헐적일 것으로 예상했습니다. 상시로 띄워 두는 프록시 서버를 두는 대신 NLB 하나를 여러 서비스가 함께 쓰는 쪽을 택했고 그다음으로 확장성과 관리 용이성을 봤습니다.

### 서비스를 하나 더 붙이자 포트가 겹쳤습니다

개발 환경에서 사내 웹 서비스 A를 같은 방식으로 연결했습니다. NLB 뒤에 사내 서비스의 IP를 target으로 등록하면 VPC에서 사내망으로 이어지는 경로를 따라 요청이 전달됩니다. 이 경로는 [Direct Connect 개념 노트](https://yes-wook.github.io/posts/aws-direct-connect-basics/)에서 정리했습니다. [NLB target group](https://docs.aws.amazon.com/elasticloadbalancing/latest/network/load-balancer-target-groups.html)

문제는 사내 웹 서비스 B를 추가하려고 할 때 생겼습니다. 두 서비스가 같은 HTTP 포트를 쓰는데 NLB는 L4 장비라서 **listener 포트로만** 트래픽을 나눕니다. 같은 포트로 들어온 요청이 A로 가야 하는지 B로 가야 하는지는 HTTP의 Host 헤더를 읽어야 알 수 있는데, NLB는 Host를 보지 않습니다.

서비스마다 다른 포트를 열어 우회할 수는 있지만 서비스가 늘어날 때마다 포트를 하나씩 써야 하는 구조라면 확장성이 좋은 방법은 아니라고 판단했습니다.

## 2) Proxy: Host를 읽는 단계를 직접 만들었습니다

Host로 요청을 나누려면 NLB 뒤에 L7 단계가 하나 있어야 했습니다. 처음에는 이 단계를 직접 만들었습니다. 이미 운영 중인 EKS 클러스터에 Nginx 기반 gateway Pod를 올렸습니다.

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/serverless-internal-network-case/fig2-eks-proxy.png' | relative_url }}" alt="다른 리전 VPC의 NLB에서 Direct Connect를 거쳐 서울 리전 EKS의 Nginx gateway Pod로 가는 구조" width="1700" height="620">
  <figcaption>그림 2. NLB와 EKS는 리전이 다른 VPC에 있고, 같은 Direct Connect를 거쳐 이어집니다. gateway Pod는 Host로 목적지를 나누고, 등록되지 않은 Host는 421로 거부합니다.</figcaption>
</figure>

NLB가 있는 VPC와 EKS가 있는 VPC는 리전이 다릅니다. 두 VPC 사이에 피어링이나 Transit Gateway는 없지만, 두 VPC가 같은 Direct Connect에 연결되어 있어서 NLB의 target으로 서울 리전 EKS 노드를 등록할 수 있었습니다. 피어링 없이 다른 리전 VPC끼리 통신되는 이유는 [Direct Connect 개념 노트의 덧붙임](https://yes-wook.github.io/posts/aws-direct-connect-basics/#덧붙여-다른-리전의-vpc끼리도-통신됐던-이유)에서 정리했습니다.

gateway가 열린 프록시가 되지 않도록 다음 원칙을 지켰습니다.

- Host마다 upstream을 고정했습니다. 요청에 담긴 Host 값은 목적지로 쓰지 않습니다.
- 등록되지 않은 Host는 `421 Misdirected Request`로 거부합니다.
- 서비스 포트와 health check 포트는 따로 뒀습니다.
- 접근 로그에는 상태 코드와 처리 시간만 남기고 URL·쿼리·인증 헤더는 남기지 않았습니다.
- Pod 2개를 서로 다른 노드에 두고, root가 아닌 사용자와 읽기 전용 파일 시스템으로 실행합니다.

배포 전에는 컨테이너 이미지 보안 점검과 패치 과정도 따로 거쳤습니다. 개발 환경에서 사내 웹 서비스 두 곳까지 연결되는 것을 확인했습니다.

동작은 했지만 운영 관점에서 보면 걸리는 부분이 있었습니다. Nginx 설정을 만드는 코드, 이미지 빌드와 점검, Kubernetes 배포, NLB target 등록까지 모두 직접 만든 것이었습니다. 제가 아닌 다른 사람이 이 구조를 이어받아 수정하고 배포하기는 어려워 보였습니다. 서비스를 하나 추가할 때마다 이 과정을 다시 거쳐야 한다는 점도 부담이었습니다.

## 3) ALB Host rule: 도메인 기준으로 나눴습니다

Host를 읽는 일은 ALB도 할 수 있습니다. 직접 만든 gateway 대신 internal ALB를 NLB 뒤에 두는 방식을 개발해 기존 Proxy 방식과 비교했습니다.

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/serverless-internal-network-case/fig3-alb-host-rule.png' | relative_url }}" alt="NLB 뒤에 internal ALB를 두고 Host rule로 target group을 나누는 구조" width="1460" height="540">
  <figcaption>그림 3. PrivateLink와 NLB는 그대로 두고, 그 뒤의 분기를 ALB listener rule로 옮겼습니다. 서비스를 추가할 때는 target group과 rule만 늘리면 됩니다.</figcaption>
</figure>

PrivateLink의 endpoint service는 NLB에 연결되므로 Serverless에서 들어오는 앞부분은 그대로 두고, NLB 뒤를 ALB로 넘겼습니다. ALB에서는 서비스마다 target group을 만들고 Host rule로 연결합니다. 등록되지 않은 Host는 기본 규칙에서 거부합니다. [ALB listener rules](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/listener-update-rules.html)

두 방식을 비교하면 다음과 같습니다.

| | Proxy(EKS의 Nginx Pod) | ALB Host rule |
|---|---|---|
| 분기 기준 | Nginx 설정의 Host별 upstream | 콘솔·IaC에 보이는 Host rule |
| 서비스 추가 | 설정 생성, 이미지·배포, 검증 | target group과 rule 추가 |
| 직접 관리할 것 | 이미지 패치, Pod 배치, NodePort | rule과 target group |
| 다른 사람이 이어받기 | 코드와 배포 절차를 알아야 함 | AWS 리소스만 보고 구조를 이해할 수 있음 |

도메인 기준으로 규칙이 바로 보이니 Proxy보다 직관적으로 운영할 수 있었고 실제로 써 보니 괜찮았습니다. 그래서 ALB를 주 경로로 두고 Proxy는 문제가 생기면 돌아갈 수 있는 백업으로 남겼습니다.

## 4) Lambda: 바뀌는 IP를 따라가게 했습니다

### 목적지 IP가 바뀌어도 알 수 없었습니다

ALB 방식을 시험 단계에서 계속 쓰는 구성으로 옮기려고 하자 다른 문제가 보였습니다. ALB target group에는 목적지를 **IP로** 등록합니다. 그런데 목적지 서비스는 도메인으로 운영되고, 그 도메인이 가리키는 IP는 언제든 바뀔 수 있습니다. 목적지 도메인은 Route 53처럼 제가 관리하는 DNS에 있지 않아서 IP가 바뀌었다는 것을 알려 주는 장치가 없었고, target group은 예전 IP를 그대로 들고 있게 됩니다.

이 문제는 내부 VPC 서비스 쪽에서도 같았습니다. NLB 뒤에 다른 ALB를 IP로 등록한 경우, 그 ALB의 노드 IP가 바뀌면 target이 낡습니다. 이때 NCC의 endpoint 상태는 여전히 `ESTABLISHED`로 보이기 때문에, 연결 설정은 정상인데 요청은 timeout이 나는 상황이 생깁니다.

DNS 조회 위치도 고려해야 했습니다. Serverless에서 목적지 도메인을 조회하면 원래 서비스 IP 대신 PrivateLink endpoint 주소가 나옵니다. VPC 밖에서 실행되는 Lambda는 사내 DNS를 조회하지 못했습니다. 그래서 목적지 IP 조회는 사내 DNS에 닿을 수 있는 VPC 안의 Lambda에서 하도록 바꿨습니다.

### 동기화 규칙

Lambda를 EventBridge로 10분마다 실행해 목적지 도메인을 조회하고 target group을 맞추도록 했습니다. 잘못 동기화하면 멀쩡한 연결을 끊을 수 있어서, 넣는 것보다 빼는 것을 더 조심스럽게 설계했습니다.

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/serverless-internal-network-case/fig4-lambda-target-sync.png' | relative_url }}" alt="EventBridge와 Lambda가 사내 DNS를 조회해 ALB target group을 동기화하는 구조" width="1460" height="660">
  <figcaption>그림 4. Lambda가 정해 둔 도메인의 현재 IP를 조회한 뒤, 새 IP를 먼저 등록하고 예전 IP는 다음 회차에 제거할지 판단합니다. IP는 가상 표기입니다.</figcaption>
</figure>

1. 정해 둔 도메인만 조회합니다. 결과가 비어 있거나 허용 범위 밖의 주소가 나오면 아무것도 바꾸지 않습니다.
2. 새 IP가 있으면 먼저 등록합니다. 같은 실행에서 기존 target은 제거하지 않습니다.
3. 다음 실행에서 새 target이 **모두** healthy일 때만 예전 IP를 제거합니다.
4. 제거 직전에 DNS와 target 상태를 다시 확인하고 하나라도 맞지 않으면 기존 target을 남겨 둡니다.
5. 라우트 테이블과 보안 그룹은 자동으로 넓히지 않습니다. 허용되지 않은 대역으로 IP가 바뀌면 알림만 보냅니다.
6. 동시 실행은 1개로 제한하고 자동 재시도는 끕니다. 결과가 불확실하면 다음 실행에서 실제 상태를 다시 읽습니다.

이 방식이 무중단을 보장하지는 않습니다. 10분 주기에 health check 시간이 더해지고 DNS TTL이나 목적지 서버 교체 방식에 따라 공백이 생길 수 있습니다. 그래도 IP가 바뀐 사실을 사람이 알아채기 전까지 방치되는 상황은 막을 수 있었습니다.

돌아보면 이 단계에서 직접 관리하는 구성 요소가 하나 더 늘었습니다. NLB, ALB, target group, 동기화 Lambda와 알람까지 Serverless에서 내부 서비스로 가는 길 하나에 꽤 많은 부품이 붙었습니다.

## 5) PNG: 새로 나온 선택지를 검토했습니다

이 무렵 블로그 글을 보고 Databricks의 **Private Network Gateway(PNG)**를 알게 됐습니다. 지금까지 직접 붙여 온 부품들이 하던 일을 관리형으로 제공하는 기능에 가까워 보였습니다. [Private network gateway](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/)

### 어떻게 동작하나

공식 문서 기준으로 정리하면 다음과 같습니다.

- 고객 VPC의 subnet 하나와 보안 그룹, Databricks가 맡을 IAM role을 제공하면 Databricks가 그 subnet에 네트워크 인터페이스를 만듭니다.
- Serverless는 그 subnet이 닿을 수 있는 곳까지 갈 수 있습니다. Direct Connect나 VPN으로 이어진 온프레미스도 포함됩니다.
- 리소스마다 private endpoint를 따로 만들 필요가 없습니다. 고객 방화벽을 거치게 하거나 고정된 출발지 IP를 쓰는 것도 가능합니다.
- 별도 객체 없이 기존 NCC 안에 만듭니다.

Databricks는 Serverless의 나가는 트래픽을 다음 우선순위로 처리합니다.

| 우선순위 | 경로 | 적용 대상 |
|---:|---|---|
| 1 | Private endpoint rule(PrivateLink) | rule이 있는 특정 리소스 |
| 2 | S3·DynamoDB gateway endpoint | 해당 서비스 트래픽 |
| 3 | Private network gateway | 지정한 목적지, 또는 남은 전체 트래픽 |
| 4 | 기본 Serverless egress | 그 밖의 트래픽 |

문서는 PNG가 PrivateLink를 대체하지 않고 보완한다고 설명합니다. 특정 관리형 리소스에 비공개로 직접 연결할 때는 PrivateLink를, VPC 안이나 VPC와 이어진 네트워크의 여러 리소스에 닿을 때는 PNG를 쓰라는 구분입니다.

지금까지의 단계와 비교하면 차이가 분명합니다.

| | 1~4단계(PrivateLink + NLB/ALB + Lambda) | PNG |
|---|---|---|
| 서비스 추가 | rule, target group, 동기화 설정 추가 | 목적지 지정 |
| 목적지 IP 변경 | 직접 동기화 | VPC의 라우팅과 DNS를 따름 |
| 연결 범위 | 등록한 서비스만 | subnet이 닿는 네트워크 전체가 후보 |

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/serverless-internal-network-case/fig5-privatelink-vs-png.png' | relative_url }}" alt="PrivateLink 방식과 PNG 방식의 연결 범위 비교" width="1460" height="600">
  <figcaption>그림 5. 1~4단계 구조는 등록한 서비스에만 닿습니다. PNG는 고객 subnet에 생기는 네트워크 인터페이스를 거치므로, 그 subnet이 닿는 곳 전체가 연결 후보가 됩니다. 공식 문서 설명을 바탕으로 그린 개념도입니다.</figcaption>
</figure>

### 신청까지만 하고 멈춘 이유

Private Preview라서 Databricks 담당자를 통해 신청만 하고 직접 구축해 보지는 않았습니다.

멈춘 이유는 두 가지입니다. 하나는 시점입니다. Private Preview 동안은 지원 리전과 가용 영역이 제한되고 subnet도 하나만 쓸 수 있으며 설정도 REST API로만 할 수 있습니다. 운영에 넣기에는 아직 이르다고 판단했습니다. [Configure a private network gateway](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/configure-private-network-gateway)

다른 하나는 연결 범위입니다. 1~4단계 구조는 번거로운 대신 등록한 서비스에만 연결됩니다. PNG는 subnet이 닿는 곳이라면 사내망까지 Serverless에서 갈 수 있게 됩니다. 외부 서비스의 컴퓨팅을 내부망과 사내망에 넓게 잇는 구조이므로, 기술적으로 가능한지보다 정책상 허용되는지를 먼저 보안팀에 확인해야 한다고 생각했습니다.

## 정리

"Serverless에서 내부 서비스에 어떻게 닿게 하나"라는 질문에 답을 네 번 고쳤고, 다섯 번째 후보는 검토 단계에 있습니다. 돌아보면 단계마다 판단 기준이 하나씩 늘었습니다.

| 단계 | 기준 |
|---|---|
| NCC + NLB | 비용을 줄이면서 연결되는가 |
| Proxy | 서비스가 늘어도 확장할 수 있는가 |
| ALB | 다른 사람이 이어받아 운영할 수 있는가 |
| Lambda | 목적지가 바뀌어도 계속 동작하는가 |
| PNG | 연결 범위가 정책상 허용되는가 |

비슷한 연결을 다시 만든다면 다음 순서로 확인하겠습니다.

1. 연결할 서비스가 앞으로 몇 개까지 늘어날지, 같은 포트를 쓰는지 먼저 봅니다. NLB만으로 충분한지 여기서 갈립니다.
2. 직접 만든 부품을 다른 사람이 이어받을 수 있는지 봅니다. 동작하는 것과 운영할 수 있는 것은 다릅니다.
3. target을 IP로 등록한다면 그 IP가 언제 바뀌는지, 바뀌면 누가 알아채는지 정합니다.
4. endpoint 상태가 아니라 Serverless에서 실제로 보낸 요청의 응답으로 완료를 판단합니다.
5. 새 관리형 기능이 나오면 다시 비교하되, 연결이 넓어지는 기능일수록 보안 검토를 먼저 받습니다.

네트워크로 연결되는 것과 그 연결이 허용되는 것은 별개입니다. 사내망까지 이어지는 연결은 개발 환경에서 시험한 뒤 검토를 거쳐 제거했고, 이 경험 때문에 PNG도 구축보다 검토를 먼저 하기로 했습니다.

## 참고자료

- [Databricks: Private Link concepts](https://docs.databricks.com/aws/en/security/network/concepts/privatelink-concepts)
- [Databricks: Configure private connectivity to resources in your VPC](https://docs.databricks.com/aws/en/security/network/serverless-network-security/pl-to-internal-network)
- [Databricks: Private network gateway](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/)
- [Databricks: Configure a private network gateway](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/configure-private-network-gateway)
- [AWS: Target groups for Network Load Balancers](https://docs.aws.amazon.com/elasticloadbalancing/latest/network/load-balancer-target-groups.html)
- [AWS: Listener rules for Application Load Balancers](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/listener-update-rules.html)
