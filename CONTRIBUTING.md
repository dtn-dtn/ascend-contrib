# Contributing

## 1. 新建一条贡献

```bash
cp -r _templates/contribution contributions/2026-12-<model>-<hw>-<topic>-<short-id>
```

命名用小写 kebab-case，以 `YYYY-MM` 开头，明确包含模型与硬件；同一问题跨多个
模型/硬件时**共用一条贡献目录**，在 `meta.yaml` 的 `axes` 里列多个值。

## 2. meta.yaml 必填字段

- `id` / `title` / `kind` / `status`
- `axes`: `framework`, `model`, `hardware`, `topic`（均为列表）
- `upstream`: `repo`, `issues`, `prs`
- `environment_refs`: 指向 `environments/*.yaml` 的 ID
- `evidence_level`: 证据等级列表，`[官]` 官方资料、`[测]` 原始实测、`[论]` 整理汇总、`[推]` 待验证推断
- 全仓文件哈希统一维护在根目录 `SHA256SUMS.txt`（单份清单，不重复建子清单）

## 3. 状态机

`drafted` -> `posted` -> `under-review` -> `merged` / `rejected` / `workaround`

`drafted` 允许存在 `<YOUR_...>` 占位符；一旦进入 `posted` 及以上，
`tools/validate.py` 会拒绝任何未替换占位符。

## 4. 脱敏与体积

- 禁止提交：API key、密码、云主机 IP / SSH 端口、本地工作区绝对路径、内部客户信息。
- 大产物（weight、GB 级张量/日志）不入库；仓库只保留小摘要、关键分析文本与
  `SHA256SUMS.txt`，大文件放在外部归档并在 `meta.yaml` 的 `external_archive` 注明。
- 统一 LF 换行（`.gitattributes`），避免 Git for Windows 的 CRLF 破坏 patch 与脚本。

## 5. 归属与 DCO

上游（Apache-2.0 + DCO 1.1，开发者来源声明）提交使用本人 GitHub 账号与
已验证邮箱，执行 `git commit -s` 生成 `Signed-off-by` 行；开启 commit signing
以获得 `Verified` 标记。先在仓库推送/发 issue 固定时间戳，再向上游开 PR。
