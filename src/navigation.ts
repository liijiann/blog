import { getPermalink, getBlogPermalink, getAsset } from './utils/permalinks';

// 顶部菜单
export const headerData = {
  links: [
    { text: '首页', href: getPermalink('/') },
    { text: '博客', href: getBlogPermalink() },
    { text: '书架', href: getPermalink('/books') },
    { text: '关于', href: getPermalink('/#about') },
  ],
};

// 页脚
export const footerData = {
  name: 'Jian Li',
  rss: getAsset('/rss.xml'),
};
