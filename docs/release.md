# RattleCV 自动发版

在 GitHub 的 **Actions → Release RattleCV → Run workflow** 选择 main，填写 Python 版本，例如 `0.7.0a1`。不要填写前缀 v。**默认不勾选 `dry_run`，验证通过后会正式发布到 GitHub 和 PyPI。** 如果只想演练，请在运行前勾选 `dry_run`。

## 演练

工作流按相同的基线、版本和 Git 元数据生成候选提交。三个版本声明分别写入 pyproject.toml、python/rattlecv/__init__.py 和 MODULE.bazel。示例对应 Bazel 版本 `0.7.0-alpha.1`。支持 a、b、rc 和正式版本，不允许降级。

完整检查包括 Rattle 测试、证明产物、全部反向用例、x86 模型、Python 测试和 wheel 验证。通过后可从该次运行下载 tested-distributions 和 registry-source。演练不会更新远端 main、创建标签、发布 Release 或上传 PyPI。若切换了分支或合并了新提交，应以最新 main 再次演练。

## 正式发布

1. 工作流校验候选提交与验证任务一致。仓库必须允许 GitHub Actions 写入 main 和版本标签。受保护分支拒绝写入时流程会停止，不绕过保护规则。
2. 通过原子推送更新 main 和 v 开头的标签。验证期间如果 main 前进，重新从最新 main 发起。已有标签只能对应同一提交，不能覆盖。
3. 创建 GitHub Release。带 a、b 或 rc 的版本标记为预发布。上传 git archive 源码包、SHA-256 文件和 source.json。相同名称的现有附件必须字节一致。
4. 发布任务再次核验发行包摘要，使用原 publish.yml 的 PyPI Trusted Publishing 身份上传。GitHub 与 PyPI 不能作为一个事务回滚。上传中断时先检查两个平台，避免重复发布或改写已有版本。
5. 手动发布已有 GitHub Release 仍会触发校验和附件上传。该路径要求标签提交的三个版本号已经一致，不会补改旧标签。

## Rattle on Legs

以示例版本为例，附件 rattlecv-0.7.0-alpha.1.tar.gz 的顶层目录是 rattlecv-0.7.0-alpha.1。source.json 提供下载地址、strip_prefix 和 SHA-256 的 Base64 完整性值。登记时使用上传的附件，避免依赖 GitHub 自动生成的源码下载链接。

这些材料可供注册中心维护者使用。外部仓库仍需更新模块目录和 metadata.json。本工作流不写入第三方仓库，也不代表对方已收录。
