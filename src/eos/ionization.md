# Ar 逐级电离能

下表列出 [EOS 生成器](generate.py) 使用的孤立 Ar 原子和离子逐级电离能 $\chi_q$，对应 $\mathrm{Ar}^{q+}\rightarrow\mathrm{Ar}^{(q+1)+}+e^-$。能量单位为 eV；这些是每一步移除一个电子的能量，不是从中性 Ar 开始累计的能量。

| 级数 | 初始电荷 $q$ | 光谱符号 | 电离能 $\chi_q$（eV） |
| ---: | ---: | :--- | ---: |
| 1 | 0 | Ar I | 15.759610 |
| 2 | 1 | Ar II | 27.62995 |
| 3 | 2 | Ar III | 40.735 |
| 4 | 3 | Ar IV | 59.58 |
| 5 | 4 | Ar V | 74.84 |
| 6 | 5 | Ar VI | 91.29 |
| 7 | 6 | Ar VII | 124.41 |
| 8 | 7 | Ar VIII | 143.458 |
| 9 | 8 | Ar IX | 422.60 |
| 10 | 9 | Ar X | 479.84 |
| 11 | 10 | Ar XI | 540.4 |
| 12 | 11 | Ar XII | 619.0 |
| 13 | 12 | Ar XIII | 685.47 |
| 14 | 13 | Ar XIV | 755.13 |
| 15 | 14 | Ar XV | 855.47 |
| 16 | 15 | Ar XVI | 918.33 |
| 17 | 16 | Ar XVII | 4120.6653 |
| 18 | 17 | Ar XVIII | 4426.2225 |

Ar I 取自 [NIST Atomic Data for Argon](https://physics.nist.gov/PhysRefData/Handbook/Tables/argontable1.htm)，Ar II–XVIII 取自 [Saloman (2010)](https://doi.org/10.1063/1.3337661) 中的数值；表中精度按当前代码保留。这里记录的是模型使用值，不自动随 NIST ASD 更新。

执行 `python -m src.eos.plot` 可绘制当前 EOS 表的平均电荷 $\bar Z$。图中的虚线为 $\bar Z=0.5,1.5,\ldots,17.5$：它们是平均电荷的等值线，不是逐级电离能，也不代表某个单一电荷态的精确边界。颜色条整数刻度表示平均电荷为整数的位置。
