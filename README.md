# LLamaSharp Self-Contained

Replica do fluxo do projeto `foundrylocal-self-contained`, mas usando LLamaSharp como backend local.

## O que ja existe

- Menu interativo em pt-BR
- Selecao de modelo default
- Persistencia de `default-model.json`
- Catalogo local de modelos em `.llamasharp-local/model-catalog.json`
- Download automatico dos arquivos GGUF definidos no catalogo
- Fluxo de pesquisa em 3 etapas: Researcher -> Critic -> Summarizer
- Fluxo de descricao de imagem com modelo multimodal e projector
- Troca segura de sessao entre modo texto e modo imagem

## Estrutura local em runtime

Na primeira execucao o app cria:

- `.llamasharp-local/model-catalog.json`
- `.llamasharp-local/default-model.json`
- `.llamasharp-local/models/`
- `.llamasharp-local/logs/`

## Catalogo de modelos

O arquivo `model-catalog.json` no projeto e copiado para o output. Na primeira execucao ele e usado para semear o catalogo local do app.

Cada entrada define:

- `alias`
- `variantId`
- `inputModalities`
- `contextSize`
- `gpuLayerCount`
- `maxTokens`
- `files[]` com `kind`, `fileName` e `downloadUrl`

Para modelos vision, mantenha ao menos:

- um arquivo `kind = model`
- um arquivo `kind = projector`

## Como executar

```bash
dotnet run
```

## Observacoes

- Os links do catalogo apontam para artefatos GGUF hospedados no Hugging Face.
- O primeiro download pode ser grande, especialmente no modelo multimodal.
- Se quiser usar outros modelos, ajuste `model-catalog.json` e remova `.llamasharp-local/model-catalog.json` para forcar novo seed local.
