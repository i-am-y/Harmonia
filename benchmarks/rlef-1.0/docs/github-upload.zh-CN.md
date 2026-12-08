# 将 RLEF 1.0 上传到 GitHub

交付的 `RLEF/` 是仓库根目录，`RLEF-1.0-GitHub.zip` 是它的压缩包。
GitHub 仓库中应直接出现 `README.md`、`pyproject.toml`、`LICENSE`、`src/`、`tests/`、`docs/`、`.github/` 等，不要只上传 ZIP 文件，也不要再套一层 `RLEF/`。

## 推荐：Git 上传

1. 在自己的 GitHub 账号下创建一个名为 `RLEF` 的空仓库。不要重复生成 README 或许可证。
2. 在本地 `RLEF` 根目录打开终端，运行以下命令。将示例 URL 替换为刚创建的仓库地址。

```bash
git init
git add .
git commit -m "Release RLEF 1.0"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/RLEF.git
git push -u origin main
git tag 1.0
git push origin 1.0
```

这是手动发布说明，本次整理没有创建远程仓库或执行推送。

## 网页上传

解压 ZIP，打开 GitHub 仓库的 **Add file → Upload files**，上传根目录内的文件与文件夹。
确保 `.github/`、`.gitignore`、`.gitattributes` 也被包含；使用 Git 上传更便于完整保留这些文件和行尾规则。
网页上传限制以 [GitHub 官方说明](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository) 为准。

## 创建 Release

标签使用 `1.0`，标题为 `RLEF 1.0`，介绍可使用 [release-notes-1.0.md](release-notes-1.0.md)。
交付目录中另有源码分发包与 wheel，可作为 Release 附件，不必提交到源码目录。

`CITATION.cff` 已填写作者 Longfei Hu、版本 1.0 和 MIT 许可。仓库 URL 与 DOI 未虚构；发布后如获得 DOI，再补入引用信息。
上传后检查 Actions 的实际运行结果。仓库包含 CI 配置，但本地准备不代表 GitHub 已通过 CI。
