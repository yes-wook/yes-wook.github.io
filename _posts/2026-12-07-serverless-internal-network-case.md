---
layout: post
title: "서버리스에서 내부 서비스까지 — NLB, Proxy, ALB와 PNG 선택 기준"
subtitle: "서비스가 늘어날 때 달라지는 라우팅과 운영 부담"
description: "Databricks Serverless에서 내부 API를 호출하는 설계 예시로 PrivateLink, Host 기반 라우팅과 대상 주소 관리 방법을 비교합니다."
date: 2026-12-07 12:00:00 +0900
categories: ["실무 사례"]
tags: [Databricks, Serverless, AWS, PrivateLink, NLB, ALB, Lambda, Networking]
comments: true
---

## 같은 포트를 쓰는 API가 늘어난다면

분석 작업에서 내부 API를 호출한다고 가정해 보겠습니다. 처음에는 한 곳으로만 요청을 보내면 됩니다. 그런데 같은 포트를 쓰는 서비스가 추가되면 어떤 기준으로 목적지를 나눌까요?

이 글에서는 가상의 서비스 A와 B를 두고, 연결할 대상이 늘어날 때 어떤 선택지가 있는지 살펴봅니다.

| 요구 사항 | 검토할 구성 | 운영할 때 확인할 점 |
|---|---|---|
| 특정 서비스에만 연결 | NCC와 PrivateLink, NLB | 연결 승인과 대상 상태 |
| 여러 도메인으로 요청 분기 | ALB의 Host 규칙 | 인증서와 기본 규칙 |
| 요청별로 별도 처리 필요 | 직접 관리하는 프록시 | 설정 검증, 배포와 패치 |
| 대상 IP가 자주 변경 | 대상 그룹 동기화 | DNS 오류와 변경 중 가용성 |
| 다수의 리소스에 접근 | Private Network Gateway | 접근 범위와 통제 방식 |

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

## Host를 어디에서 읽을까?

예를 들어 `a.example.com`과 `b.example.com`을 같은 진입점으로 연결하더라도 요청의 Host에 따라 서로 다른 대상 그룹으로 보낼 수 있습니다.

**ALB를 쓰는 방법**은 NLB 뒤에 internal ALB를 두고 리스너에 도메인별 규칙을 추가하는 겁니다. HTTPS라면 ALB에서 HTTP 헤더를 읽을 수 있도록 TLS 종료 위치와 인증서도 함께 정합니다. 등록되지 않은 Host에는 기본 규칙으로 오류를 반환할 수 있습니다.

**프록시를 직접 관리하는 방법**도 있습니다. 요청을 변환하거나 서비스마다 별도의 처리가 필요하다면 유용합니다. 이때 허용한 도메인과 목적지를 미리 매핑하고 설정 변경을 테스트할 방법도 마련해야 합니다. 단순한 분기만 필요하다면 배포와 패치까지 맡을 가치가 있는지 먼저 따져보는 게 좋습니다.

## 도메인은 그대로인데 IP가 바뀐다면

대상 그룹에 IP를 직접 등록하면 서비스의 DNS 레코드가 바뀌어도 기존 주소가 남을 수 있습니다. 이 경우 EventBridge와 Lambda로 주기적으로 DNS 결과와 등록 대상을 비교하는 방식을 고려할 수 있습니다.

여기서 중요한 건 조회에 실패했을 때입니다. DNS 응답을 받지 못한 상황을 대상이 모두 사라진 것으로 해석하면 정상적인 연결까지 끊길 수 있습니다. 조회에 실패하면 기존 대상을 유지하고, 주소가 바뀌면 새 대상의 상태를 확인한 뒤 기존 대상을 정리하도록 설계할 수 있습니다.

## 연결할 서비스가 계속 늘어난다면

서비스마다 연결을 등록하는 방식은 접근 대상을 명시하기 쉽습니다. 반면 대상이 늘수록 등록과 변경 작업도 늘어납니다. 이때는 Private Network Gateway(PNG)도 비교 대상이 됩니다. 도입 전에는 공식 문서에서 사용하려는 환경의 지원 범위를 확인하고, 연결 가능한 네트워크와 허용할 목적지를 구분해 검토해야 합니다.

선택 기준은 간단합니다. 다음 서비스가 추가될 때 누가 어떤 설정을 바꿔야 할까요? 도메인 규칙만 추가하면 되는지, 새 프록시를 배포해야 하는지, 네트워크 정책을 다시 검토해야 하는지 적어 보면 운영 부담을 비교하기 쉽습니다.

## 참고자료

- [Databricks: Private Link concepts](https://docs.databricks.com/aws/en/security/network/concepts/privatelink-concepts)
- [Databricks: Configure private connectivity to resources in your VPC](https://docs.databricks.com/aws/en/security/network/serverless-network-security/pl-to-internal-network)
- [Databricks: Private network gateway](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/)
- [Databricks: Configure a private network gateway](https://docs.databricks.com/aws/en/security/network/serverless-network-security/private-network-gateway/configure-private-network-gateway)
- [AWS: Target groups for Network Load Balancers](https://docs.aws.amazon.com/elasticloadbalancing/latest/network/load-balancer-target-groups.html)
- [AWS: Listener rules for Application Load Balancers](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/listener-update-rules.html)
