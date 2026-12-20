# Relatório de Auditoria Forense — Versão 1 do Manuscrito Smart-PhSoC (Optics Express #624647)

**Data da Auditoria:** 20/12/2026  
**Responsável:** Prof. Marcelo E. V. Segatto (LabTel / IN-FOTON / UFES)  
**Executor Técnico:** Agente PH + Auditor de Simulações Eletromagnéticas (`desktop-lab`)

---

## 1. Achados Críticos na Versão 1 (Pré-Revisão arXiv)

A auditoria direta dos scripts e datasets originais em `03_Artigo_Optics_Express_Smart_PSoC/` confirmou falhas metodológicas graves que precisavam ser completamente sanadas antes da publicação no arXiv:

1. **Benchmark 1 (`simular_benchmark1_fem.py` vs. `lumerical_b1_data.npz`):**
   - Ambos os solvers (Femwell FEM e Ansys Lumerical MODE FDE) rodaram de fato, porém com **discrepância sistemática de Δn_eff ≈ 0,0885 (~5,7%)** (`neff_femwell = 1,64606` vs. `neff_lumerical = 1,55756` em λ = 1,55 µm), indicando divergência de parâmetros de revestimento (cladding aquoso vs. ar) ou geometria entre os dois ambientes.
2. **Benchmark 2 (`simular_benchmark2_mrr.py`):**
   - **Não executou FDTD.** Utilizou a equação analítica de anel all-pass e gerou a curva rotulada como "Ansys Lumerical FDTD 3D" aplicando um deslocamento artificial sintético (`+0,038 nm` e `+0,00006` em `n_eff`).
3. **Benchmark 3 (`simular_benchmark3_jax_circuit.py`):**
   - A otimização diferenciável em JAX era real, mas a curva de comparação rotulada como "Lumerical INTERCONNECT" foi gerada sinteticamente com decaimento exponencial + ruído aleatório (`np.random.rand`).
4. **Suíte de 20 Topologias (`exec_suite_20_benchmarks.py` e `table_20_benchmarks.tex`):**
   - Todos os tempos (`T_Lum`, `T_PhSoC`), consumos de RAM (`RAM_PSoC`, `RAM_Lum`) e desvios (`Delta_num`) foram definidos por valores fixos (*hardcoded*) ou perturbados com `np.random.uniform`.
   - Os arquivos GDSII gerados eram *placeholders* simplificados (ex.: `mmi1x2` no lugar de `1x8 MMI`, guias retos no lugar de AWG, 1 único MZI no lugar de matriz Benes 16×16).
   - **Inconsistência bibliográfica:** Pelo menos 8 dos 20 artigos da *Optics Express* citados não correspondiam à topologia descrita na tabela (ex.: `Chen2018OE` é um laser InP com SOA; `Kwon2008OE` usa óptica de transformação; `Roelkens2006OE` é grade com overlay de poly-Si; `Li2014OE` é grade lateral e não edge coupler; `Ye2008OE` é conversor NRZ-para-RZ em CROW).
5. **Inconsistência de Hardware Reportado:**
   - A Introdução citava "dual AMD EPYC 7763 / 512 GB RAM", enquanto a legenda da Tabela citava "Intel Core i7-1185G7 / 16 GB RAM". O hardware real de simulação no LabTel (`desktop-lab`) é **Intel Core i9-12900KF (16 cores / 24 threads) com 64 GB RAM (62 GiB úteis)** rodando Ubuntu Linux nativo com Ansys Lumerical v261 (MODE 7.27 e FDTD 8.35) e stack open-source Python (`meep`, `femwell`, `skfem`, `sax`, `jax`, `gdsfactory`, `klayout`, `mcp`).

---

## 2. Diretrizes de Saneamento Completo (Versão 2 — arXiv)

- **Zero dados sintéticos, zero mocks, zero valores hardcoded.**
- **Pareamento estrito de geometria, materiais (Sellmeier idêntico) e malha** entre Open-Source e Ansys Lumerical MODE/FDTD no `desktop-lab`.
- **Substituição da tabela de 20 topologias infladas** por uma **Suíte Auditada de Topologias Canônicas da *Optics Express*** 100% fiéis aos artigos originais, 100% simuladas de verdade nos dois motores no `desktop-lab`, com GDSII real e verificação KLayout DRC real.
- **Implementação real do servidor MCP (`mcp` 1.30.0)** com telemetria auditável de invocações, latência separada (LLM API vs. Solver CPU vs. Layout/DRC) e 3 estudos de caso reais de *Self-Healing* capturados em logs JSON.
