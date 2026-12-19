---
layout: post
title: "서버리스에서 내부 서비스까지 — NCC와 NLB의 한계, Proxy·ALB·PNG 비교"
subtitle: "같은 포트에 여러 API를 붙이려면 어디에서 요청을 나눠야 할까?"
description: "Databricks Serverless에서 내부 API를 호출하는 설계 예시로 PrivateLink, Host 기반 라우팅과 대상 주소 관리 방법을 비교합니다."
date: 2026-12-07 12:00:00 +0900
categories: ["실무 사례"]
tags: [Databricks, Serverless, AWS, PrivateLink, NLB, ALB, Lambda, Networking]
comments: true
---

## 같은 포트를 쓰는 API가 늘어난다면

분석 작업에서 내부 API를 호출한다고 가정해 보겠습니다. 처음에는 한 곳으로만 요청을 보내면 됩니다. 그런데 같은 포트를 쓰는 서비스가 추가되면 어떤 기준으로 목적지를 나눌까요?

이 글에서는 가상의 서비스 A와 B를 두고, 연결할 대상이 늘어날 때 어떤 선택지가 있는지 살펴봅니다.

## NCC와 NLB만으로 어디까지 가능할까?

가령 `https://a.example.com`과 `https://b.example.com`을 같은 엔드포인트로 호출한다고 해보죠. 둘 다 HTTPS 기본 포트를 씁니다. NCC에 두 도메인을 등록하면 요청도 알아서 A와 B로 나뉠까요?

여기서 **어디로 연결할지**와 **도착한 요청을 어느 서비스로 보낼지**가 갈립니다. NCC의 private endpoint rule로 두 이름을 같은 진입점에 연결할 수 있어도, 그 뒤의 NLB 리스너는 HTTP Host를 읽어 대상 그룹을 고르지 않습니다. A와 B가 같은 포트를 써도 진입점이 각각 다르면 이 문제는 생기지 않습니다.

### 대안 비교

| 구성 | 요청을 구분하는 기준 | 선택할 만한 상황 | 감수할 부담 |
|---|---|---|---|
| NCC + PrivateLink + NLB | 진입점 또는 포트 | 서비스가 적고 호출 포트를 정할 수 있음 | 서비스마다 연결이나 포트 관리 |
| NLB + 직접 운영하는 Proxy | Host, 경로, 직접 작성한 처리 규칙 | 요청 변환이나 별도 로직이 필요함 | 패치, 장애 대응, 설정 배포와 롤백 |
| NLB + ALB | HTTP Host 또는 경로 규칙 | 여러 API가 같은 포트를 쓰고 표준 규칙으로 충분함 | 로드밸런서 추가 비용, 인증서와 대상 그룹 관리 |
| Private Network Gateway(PNG) | 연결한 서브넷에서 목적지까지의 네트워크 경로 | 접근할 리소스가 다양하고 자주 바뀜 | 접근 범위 검토와 네트워크 정책 관리 |

**Proxy와 ALB**를 고를 때는 같은 진입점에 도착한 요청을 어떻게 나눌지 비교합니다. **PNG**를 검토할 때는 한 단계 앞에서, 서비스별로 진입점을 만드는 방식을 계속 유지할지부터 생각하게 됩니다. PNG를 써도 여러 API가 같은 주소와 포트를 공유한다면 HTTP 요청을 나누는 역할은 여전히 필요합니다.

## 서비스 단위로 연결하기

**NCC(Network Connectivity Configuration)**는 Databricks 계정 수준에서 관리하는 리전별 네트워크 설정입니다. NCC에 **private endpoint rule**을 추가하면 Serverless가 PrivateLink로 고객 VPC의 서비스에 접근할 수 있습니다. 같은 리전의 여러 워크스페이스에 하나의 NCC를 연결할 수 있습니다. [Databricks Private Link 개념](https://docs.databricks.com/aws/en/security/network/concepts/privatelink-concepts)

| 구성 요소 | 역할 |
|---|---|
| NCC | Serverless의 연결 설정을 관리하고 워크스페이스에 적용 |
| Private endpoint rule | 연결할 endpoint service와 호출할 도메인 지정 |
| VPC endpoint service | PrivateLink로 제공할 서비스의 접점 |
| internal NLB | 들어온 요청을 listener 포트별 target group으로 전달 |

서비스 A에 대한 연결을 만들 때는 서비스 제공자가 NLB를 기반으로 연결할 엔드포인트 서비스를 구성하고, 호출하는 쪽에서 해당 서비스를 가리키는 규칙을 추가할 수 있습니다. 연결 승인이 필요하다면 승인 상태까지 확인합니다.

여기에 서비스 B를 추가해 보겠습니다. 두 서비스가 같은 포트를 쓰고 하나의 NLB 리스너를 공유한다면 포트만 보고는 목적지를 구분할 수 없습니다. 서비스별로 엔드포인트를 분리할 수도 있고, HTTP 요청이라면 Host를 읽을 수 있는 계층을 둘 수도 있습니다.

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/serverless-internal-network-case/fig1-ncc-nlb-port.png' | relative_url }}" alt="NCC, PrivateLink, NLB로 사내 웹 서비스에 연결하는 구조와 포트 충돌" width="1460" height="520">
  <figcaption>그림 1. 가상의 서비스 A와 B가 같은 포트를 사용하면 하나의 NLB 리스너에서 포트만으로 두 요청을 구분하기 어렵습니다.</figcaption>
</figure>

### 포트를 하나 더 열면 끝일까?

서비스 B만 다른 포트로 호출하면 당장 문제를 풀 수 있습니다. 호출하는 애플리케이션을 함께 바꿀 수 있고 서비스가 드물게 추가된다면 꽤 실용적인 선택입니다. 다만 호출자가 늘면 어느 서비스가 어느 포트를 쓰는지 여러 곳에서 관리해야 합니다.

| 선택지 | 서비스 C가 추가되면 | 이 방식이 맞는 조건 |
|---|---|---|
| 서비스별 진입점 | 별도 연결과 승인 절차를 준비합니다. | 서비스마다 접근 권한과 변경 주체가 다릅니다. |
| 포트 분리 | 리스너와 대상 그룹을 추가하고 호출 설정을 바꿉니다. | 호출자가 적고 접속 포트를 바꿀 수 있습니다. |
| Host 분기 | 도메인, 인증서 적용 범위, 라우팅 규칙을 확인합니다. | 공통 포트를 유지해야 하는 HTTP 서비스가 많습니다. |

이 예시에서는 A와 B 모두 기존 URL을 유지해야 한다고 가정하겠습니다. 포트를 바꾸기 어려우니 이제 Host를 어디에서 읽을지 정해야 합니다.

## Host를 어디에서 읽을까?

예를 들어 `a.example.com`과 `b.example.com`을 같은 진입점으로 연결하더라도 요청의 Host에 따라 서로 다른 대상 그룹으로 보낼 수 있습니다.

**ALB를 쓰는 방법**은 NLB 뒤에 internal ALB를 두고 리스너에 도메인별 규칙을 추가하는 겁니다. HTTPS라면 ALB에서 HTTP 헤더를 읽을 수 있도록 TLS 종료 위치와 인증서도 함께 정합니다. 등록되지 않은 Host에는 기본 규칙으로 오류를 반환할 수 있습니다.

**프록시를 직접 관리하는 방법**도 있습니다. 요청을 변환하거나 서비스마다 별도의 처리가 필요하다면 유용합니다. 이때 허용한 도메인과 목적지를 미리 매핑하고 설정 변경을 테스트할 방법도 마련해야 합니다. 단순한 분기만 필요하다면 배포와 패치까지 맡을 가치가 있는지 먼저 따져보는 게 좋습니다.

<figure class="visual-diagram visual-wide">
  <img src="{{ '/assets/img/posts/serverless-internal-network-case/fig3-alb-host-rule.png' | relative_url }}" alt="NLB 뒤에 internal ALB를 두고 Host rule로 target group을 나누는 구조" width="1460" height="540">
  <figcaption>그림 2. NLB 뒤에 ALB를 두고 Host에 따라 서로 다른 대상 그룹으로 요청을 보내는 예시입니다.</figcaption>
</figure>

제가 두 방식을 비교할 때는 **새 서비스를 추가하는 사람이 무엇을 배포해야 하는지**부터 봅니다. 프록시 설정 변경에 이미지 빌드와 배포가 따라온다면 단순한 도메인 추가도 배포 작업이 됩니다. 반대로 이미 설정 검증과 롤백이 자동화돼 있고 요청 변환도 필요하다면 프록시를 계속 쓰는 편이 자연스럽습니다.

비용도 호출량만으로 판단하기 어렵습니다. 요청이 드물다면 로드밸런서를 추가로 유지하는 비용과 프록시를 상시 실행하는 비용부터 비교합니다. 여기에 패치와 장애 대응을 맡을 사람이 있는지도 같이 봅니다.

## 도메인은 그대로인데 IP가 바뀐다면

대상 그룹에 IP를 직접 등록하면 서비스의 DNS 레코드가 바뀌어도 기존 주소가 남을 수 있습니다. 이 경우 EventBridge와 Lambda로 주기적으로 DNS 결과와 등록 대상을 비교하는 방식을 고려할 수 있습니다.

여기서 중요한 건 조회에 실패했을 때입니다. DNS 응답을 받지 못한 상황을 대상이 모두 사라진 것으로 해석하면 정상적인 연결까지 끊길 수 있습니다. 조회에 실패하면 기존 대상을 유지하고, 주소가 바뀌면 새 대상의 상태를 확인한 뒤 기존 대상을 정리하도록 설계할 수 있습니다.

### 연결 상태는 정상인데 요청이 타임아웃된다면

엔드포인트에 `ESTABLISHED`가 표시되더라도 뒤쪽 API가 응답하는지는 따로 확인해야 합니다. 예를 들어 A는 정상이고 B만 실패한다면 공통 연결부터 다시 만들기 전에 B의 Host 규칙과 대상 상태를 먼저 살펴볼 수 있습니다.

여기서 놓치기 쉬운 게 **어디에서 DNS를 조회했는가**입니다. 호출 환경에서 서비스 이름이 PrivateLink 엔드포인트를 가리키도록 설정했다면, 그 결과를 그대로 대상 그룹에 넣어도 원본 서버의 주소를 얻을 수 없습니다. 동기화 작업에서는 원본 서비스 주소를 반환하는 DNS를 조회할 수 있어야 합니다.

| 관찰한 상황 | 동기화 작업에서 할 일 |
|---|---|
| DNS 조회 실패 또는 빈 응답 | 기존 대상을 유지하고 실패를 기록합니다. |
| 새 주소를 발견했지만 상태 확인 중 | 새 대상을 등록하고 기존 대상으로 계속 요청을 보냅니다. |
| 새 대상이 정상이고 이전 주소가 계속 빠져 있음 | 제거 직전에 DNS와 대상 상태를 다시 확인하고 이전 대상을 정리합니다. |
| 작업이 중간에 끊김 | 다음 실행에서 현재 등록 목록을 다시 읽고 차이만 반영합니다. |

주소 변경을 따라가기 위한 코드가 점점 길어진다면 처음 가정으로 돌아가 볼 만합니다. 대상 자체를 직접 등록할 수 있는 구성이라면 노드 IP를 추적하는 일을 통째로 덜 수 있습니다.

## 연결할 서비스가 계속 늘어난다면

서비스마다 연결을 등록하는 방식은 접근 대상을 명시하기 쉽습니다. 반면 대상이 늘수록 등록과 변경 작업도 늘어납니다. 이때는 Private Network Gateway(PNG)도 비교 대상이 됩니다. [Databricks의 PNG 문서](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/)에 따르면 연결한 서브넷을 통해 접근할 수 있는 대상에는 Direct Connect나 VPN으로 이어진 네트워크도 포함될 수 있습니다. 문서상 Private Preview 기능이므로 도입 전에는 사용하려는 환경의 지원 범위를 확인하고, 연결 가능한 네트워크와 허용할 목적지를 구분해 검토해야 합니다.

예를 들어 승인된 API만 개별적으로 공개해야 한다면 등록 절차가 번거로워도 서비스별 연결이 관리하기 쉽습니다. 반대로 접근 대상이 자주 바뀌고 네트워크 정책으로 허용 범위를 관리할 수 있다면 PNG를 검토할 이유가 생깁니다.

어느 쪽이든 테스트에는 허용한 API가 응답하는 경우와 허용하지 않은 목적지에 연결되지 않는 경우를 함께 넣는 게 좋습니다. 다음 서비스가 추가될 때 누가 어떤 설정을 바꿔야 할까요? 도메인 규칙만 추가하면 되는지, 새 프록시를 배포해야 하는지, 네트워크 정책을 다시 검토해야 하는지 적어 보면 운영 부담을 비교하기 쉽습니다.

## 참고자료

- [Databricks: Private Link concepts](https://docs.databricks.com/aws/en/security/network/concepts/privatelink-concepts)
- [Databricks: Configure private connectivity to resources in your VPC](https://docs.databricks.com/aws/en/security/network/serverless-network-security/pl-to-internal-network)
- [Databricks: Private network gateway](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/)
- [Databricks: Configure a private network gateway](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/configure-private-network-gateway)
- [AWS: Target groups for Network Load Balancers](https://docs.aws.amazon.com/elasticloadbalancing/latest/network/load-balancer-target-groups.html)
- [AWS: Listener rules for Application Load Balancers](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/listener-update-rules.html)
