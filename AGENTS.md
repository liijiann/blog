# 项目说明（给 AI 助手）

Jian Li 的个人主页与博客，基于 AstroWind 模板精简而来：Astro 静态站 + Tailwind CSS v4，全站中文。

## 工作约定

- 只改用户明确要求的内容；用户没提到的文字、排版、样式不要顺手改动，有疑问先问。
- 风格保持克制：暖白底色、单一绿色强调色（`--aw-color-primary`）、窄版面（`max-w-[720px]`），不加动画、阴影和卡片。
- 改完运行 `npm run build`，必要时再跑 `npx astro check` 和 `npx eslint src`。

## 目录

- `src/pages/`：首页 `index.astro`、书架 `books.astro`、博客列表与文章（`[...blog]/`）、`404.astro`、`rss.xml.ts`
- `src/data/post/`：博客文章（Markdown，支持 KaTeX 公式）；`src/data/books.yaml`：书架书单
- `src/components/`：`widgets/SiteHeader.astro`、`widgets/SiteFooter.astro`、`blog/`（文章页、列表、左侧目录 `Toc.astro`）、`common/`（元信息、主题切换等）
- `src/layouts/`：`Layout.astro`（HTML 骨架）、`PageLayout.astro`（页眉 + 内容 + 页脚）
- `src/config.yaml`：站点名、SEO 默认值、博客设置；`src/navigation.ts`：导航和页脚
- `src/assets/styles/tailwind.css`：全局样式和正文排版；`src/components/CustomStyles.astro`：颜色变量
- `vendor/integration/`：模板的配置加载集成（读取 `src/config.yaml`），一般不用改

路径别名：`~/` 指向 `src/`。

## 构建与部署

- `astro.config.ts` 里 `build.format: 'file'`，页面输出为 `blog.html` 这样的文件，配合服务器 Nginx 的 `try_files $uri $uri.html` 避免 301 跳转。
- 推送到 `main` 后由 `.github/workflows/deploy.yml` 构建并用 rsync 上传到服务器（8.220.198.46，域名 https://jiann.eu.cc），最后检查几个页面能否返回 200。
