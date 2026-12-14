# Jian Li 的个人主页与博客

基于 [AstroWind](https://github.com/arthelokyo/astrowind) 模板改造的静态网站（Astro + Tailwind CSS），线上地址：http://39.105.35.44

## 本地预览

```bash
npm install      # 第一次运行前安装依赖
npm run dev      # 本地开发，打开 http://localhost:4321 ，保存后自动刷新
npm run build    # 构建，输出到 dist/
```

## 常改的地方

| 想改什么 | 文件 |
| --- | --- |
| 首页的名字、介绍、经历、联系方式 | `src/pages/index.astro` 顶部的 `profile` 等数据 |
| 头像 | `src/assets/images/avatar.webp` |
| 博客文章 | `src/data/post/` 里的 `.md` 文件，一篇一个 |
| 书架 | `src/data/books.yaml`，封面图放在 `src/assets/images/books/` |
| 顶部导航、页脚 | `src/navigation.ts` |
| 网站名、标签页标题、分享信息 | `src/config.yaml` |
| 浏览器标签图标 | `src/assets/favicons/` |
| 颜色 | `src/components/CustomStyles.astro` |

## 上线

推送到 GitHub 的 `main` 分支后，GitHub Actions（`.github/workflows/deploy.yml`）会自动构建并上传到服务器，一两分钟后生效。
