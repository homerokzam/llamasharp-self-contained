using System.Security.Cryptography;
using System.Text.Json;
using LLama;
using LLama.Abstractions;
using LLama.Common;
using LLama.Native;
using LLama.Sampling;
using Microsoft.Extensions.Logging.Abstractions;

internal static class Program
{
	private const string ResearchModelAlias = "gemma-3-4b-it";
	private const string PreferredVariantHint = "cpu";
	private const string ApplicationName = "llamasharp-self-contained";
	private static string CurrentDefaultModelAlias = ResearchModelAlias;
	private static string? CurrentDefaultVariantId;
	private static readonly HttpClient HttpClient = new();
	private static readonly JsonSerializerOptions FileJsonOptions = new()
	{
		PropertyNameCaseInsensitive = true,
		WriteIndented = true
	};

	private static async Task Main()
	{
		string logsDir = Path.Combine(Environment.CurrentDirectory, ".logs");
		Directory.CreateDirectory(logsDir);
		AppLog.Initialize(logsDir, ApplicationName);

		AppLog.Info("startup", "Aplicacao iniciando.");
		Console.WriteLine("Iniciando LLamaSharp self-contained\n");

		string appRoot = Path.Combine(Environment.CurrentDirectory, ".llamasharp-local");
		string modelCacheDir = Path.Combine(appRoot, "models");
		string catalogPath = Path.Combine(appRoot, "model-catalog.json");
		string defaultModelPath = Path.Combine(appRoot, "default-model.json");

		try
		{
			Directory.CreateDirectory(appRoot);
			Directory.CreateDirectory(modelCacheDir);
			AppLog.Info("startup", $"Diretorios preparados. appRoot={appRoot}, modelCacheDir={modelCacheDir}, logsDir={logsDir}");
			EnsureCatalogSeeded(catalogPath);

			CatalogFile catalog = await LoadCatalogAsync(catalogPath);
			AppLog.Info("catalog", $"Catalogo carregado com {catalog.Models.Count} modelos. version={catalog.Version}");
			if (catalog.Models.Count == 0)
			{
				throw new InvalidOperationException("Nenhum modelo foi definido no catalogo local.");
			}

			ApplyPersistedDefaultSelection(defaultModelPath);
			await NormalizeDefaultSelectionAsync(catalog, defaultModelPath);
			AppLog.Info("default-model", $"Modelo default atual: alias={CurrentDefaultModelAlias}, variantId={CurrentDefaultVariantId ?? "<null>"}");

			LoadedModelSession? activeSession = null;

			while (true)
			{
				PrintMainMenu();
				string? option = Console.ReadLine()?.Trim();
				Console.WriteLine();
				AppLog.Info("menu", $"Opcao selecionada: {option ?? "<null>"}");

				switch (option)
				{
					case "1":
						activeSession = await SelectDefaultModelAsync(activeSession, catalog, defaultModelPath, modelCacheDir);
						break;
					case "2":
					{
						LoadedModelSession? nextSession = await EnsureModelSessionAsync(activeSession, AppMode.Research, catalog, modelCacheDir);
						if (nextSession is null)
						{
							continue;
						}

						activeSession = nextSession;
						await RunResearchWorkflowAsync(activeSession);
						break;
					}
					case "3":
					{
						string? imagePath = PromptImagePath();
						if (imagePath is null)
						{
							continue;
						}

						LoadedModelSession? nextSession = await EnsureModelSessionAsync(activeSession, AppMode.ImageDescription, catalog, modelCacheDir);
						if (nextSession is null)
						{
							continue;
						}

						activeSession = nextSession;
						await RunImageDescriptionWorkflowAsync(activeSession, imagePath);
						break;
					}
					case "4":
					case "sair":
						AppLog.Info("shutdown", "Encerramento solicitado pelo usuario.");
						return;
					default:
						Console.WriteLine("Opcao invalida. Escolha 1, 2, 3 ou 4.\n");
						AppLog.Warn("menu", $"Opcao invalida informada: {option ?? "<null>"}");
						break;
				}
			}
		}
		catch (Exception ex)
		{
			AppLog.Error("fatal", "Falha nao tratada na aplicacao.", ex);
			throw;
		}
		finally
		{
			AppLog.Info("shutdown", "Aplicacao finalizada.");
			Console.WriteLine("\nApp finalizado. Modelo descarregado.");
		}
	}

	private static void PrintMainMenu()
	{
		Console.WriteLine("Selecione uma opcao:");
		Console.WriteLine($"Modelo default atual: {CurrentDefaultModelAlias}");
		Console.WriteLine("1) Listar modelos, baixar e definir modelo default");
		Console.WriteLine("2) Pesquisar um tema com analise critica e resumo");
		Console.WriteLine("3) Descrever uma imagem");
		Console.WriteLine("4) Sair");
		Console.Write("Opcao: ");
	}

	private static async Task<LoadedModelSession?> SelectDefaultModelAsync(
		LoadedModelSession? currentSession,
		CatalogFile catalog,
		string defaultModelPath,
		string modelCacheDir)
	{
		List<CatalogModel> orderedModels = catalog.Models
			.OrderBy(GetModelLabel, StringComparer.OrdinalIgnoreCase)
			.ToList();

		Console.WriteLine("Modelos disponiveis no catalogo:");
		for (int index = 0; index < orderedModels.Count; index++)
		{
			CatalogModel model = orderedModels[index];
			string cached = HasAllRequiredFiles(model, modelCacheDir) ? ", cache: sim" : ", cache: nao";
			string marker = IsCurrentDefaultModel(model) ? " [default]" : string.Empty;
			Console.WriteLine($"{index + 1}) {GetModelLabel(model)} (alias: {model.Alias}, entrada: {model.InputModalities}{cached}){marker}");
		}

		Console.Write("Escolha o numero do modelo para baixar e usar como default (ou Enter para voltar): ");
		string? selection = Console.ReadLine()?.Trim();
		Console.WriteLine();
		AppLog.Info("user-input", $"Selecao de modelo informada: {selection ?? "<null>"}");

		if (string.IsNullOrWhiteSpace(selection))
		{
			AppLog.Info("default-model", "Selecao de modelo cancelada pelo usuario.");
			return currentSession;
		}

		if (!int.TryParse(selection, out int selectedIndex) ||
			selectedIndex < 1 ||
			selectedIndex > orderedModels.Count)
		{
			Console.WriteLine("Selecao invalida.\n");
			AppLog.Warn("default-model", $"Selecao de modelo invalida: {selection}");
			return currentSession;
		}

		CatalogModel selectedModel = orderedModels[selectedIndex - 1];
		AppLog.Info("default-model", $"Selecionado modelo para download/default: {DescribeModel(selectedModel)}");

		try
		{
			await EnsureModelDownloadedAsync(selectedModel, modelCacheDir);
		}
		catch (ModelDownloadException ex)
		{
			Console.WriteLine($"Falha ao baixar o modelo selecionado: {ex.Message}\n");
			AppLog.Error("download", "Falha ao baixar modelo selecionado.", ex);
			return currentSession;
		}

		CurrentDefaultModelAlias = selectedModel.Alias;
		CurrentDefaultVariantId = selectedModel.VariantId;
		await SaveDefaultSelectionAsync(defaultModelPath);
		AppLog.Info("default-model", $"Modelo default atualizado para alias={CurrentDefaultModelAlias}, variantId={CurrentDefaultVariantId}");
		Console.WriteLine($"Modelo default atualizado para: {GetModelLabel(selectedModel)}\n");

		if (currentSession is not null && !SessionMatchesModel(currentSession, selectedModel))
		{
			await SafeUnloadModelAsync(currentSession);
			Console.WriteLine("Modelo ativo descarregado para aplicar o novo default.\n");
			return null;
		}

		return currentSession;
	}

	private static void EnsureCatalogSeeded(string catalogPath)
	{
		string bundledCatalogPath = Path.Combine(AppContext.BaseDirectory, "model-catalog.json");
		if (!File.Exists(bundledCatalogPath))
		{
			AppLog.Error("catalog", $"Catalogo embutido nao encontrado: {bundledCatalogPath}");
			throw new FileNotFoundException("Arquivo model-catalog.json nao foi encontrado ao lado do executavel.", bundledCatalogPath);
		}

		CatalogFile bundledCatalog = LoadCatalogFromDisk(bundledCatalogPath) ?? throw new InvalidOperationException("Nao foi possivel carregar o catalogo embutido.");
		CatalogFile? localCatalog = File.Exists(catalogPath) ? LoadCatalogFromDisk(catalogPath) : null;

		if (localCatalog is not null && localCatalog.Version >= bundledCatalog.Version)
		{
			AppLog.Info("catalog", $"Catalogo local mantido. localVersion={localCatalog.Version}, bundledVersion={bundledCatalog.Version}");
			return;
		}

		File.Copy(bundledCatalogPath, catalogPath, overwrite: true);
		AppLog.Info("catalog", $"Catalogo local atualizado a partir do embutido. newVersion={bundledCatalog.Version}");
	}

	private static CatalogFile? LoadCatalogFromDisk(string catalogPath)
	{
		try
		{
			string json = File.ReadAllText(catalogPath);
			return JsonSerializer.Deserialize<CatalogFile>(json, FileJsonOptions);
		}
		catch
		{
			AppLog.Warn("catalog", $"Nao foi possivel desserializar catalogo: {catalogPath}");
			return null;
		}
	}

	private static async Task<CatalogFile> LoadCatalogAsync(string catalogPath)
	{
		await using FileStream stream = File.OpenRead(catalogPath);
		CatalogFile? catalog = await JsonSerializer.DeserializeAsync<CatalogFile>(stream, FileJsonOptions);
		return catalog ?? new CatalogFile();
	}

	private static void ApplyPersistedDefaultSelection(string defaultModelPath)
	{
		if (!File.Exists(defaultModelPath))
		{
			return;
		}

		try
		{
			string json = File.ReadAllText(defaultModelPath);
			DefaultModelSelectionFile? selection = JsonSerializer.Deserialize<DefaultModelSelectionFile>(json, FileJsonOptions);
			if (!string.IsNullOrWhiteSpace(selection?.Alias))
			{
				CurrentDefaultModelAlias = selection.Alias;
				CurrentDefaultVariantId = selection.VariantId;
				AppLog.Info("default-model", $"Default persistido carregado. alias={CurrentDefaultModelAlias}, variantId={CurrentDefaultVariantId ?? "<null>"}");
			}
		}
		catch
		{
			AppLog.Warn("default-model", $"Falha ao carregar default-model.json em {defaultModelPath}");
		}
	}

	private static async Task SaveDefaultSelectionAsync(string defaultModelPath)
	{
		var selection = new DefaultModelSelectionFile
		{
			Alias = CurrentDefaultModelAlias,
			VariantId = CurrentDefaultVariantId
		};

		string json = JsonSerializer.Serialize(selection, FileJsonOptions);
		await File.WriteAllTextAsync(defaultModelPath, json);
		AppLog.Info("default-model", $"Default persistido salvo em {defaultModelPath}");
	}

	private static async Task NormalizeDefaultSelectionAsync(CatalogFile catalog, string defaultModelPath)
	{
		CatalogModel? selectedModel = ResolveModel(catalog, CurrentDefaultModelAlias, CurrentDefaultVariantId, mustSupportImage: false);
		if (selectedModel is not null)
		{
			CurrentDefaultModelAlias = selectedModel.Alias;
			CurrentDefaultVariantId = selectedModel.VariantId;
			return;
		}

		CatalogModel fallbackModel = catalog.Models.First();
		CurrentDefaultModelAlias = fallbackModel.Alias;
		CurrentDefaultVariantId = fallbackModel.VariantId;
		AppLog.Warn("default-model", $"Default persistido nao existe mais no catalogo. Ajustado para {DescribeModel(fallbackModel)}");
		await SaveDefaultSelectionAsync(defaultModelPath);
	}

	private static async Task<LoadedModelSession?> EnsureModelSessionAsync(
		LoadedModelSession? currentSession,
		AppMode desiredMode,
		CatalogFile catalog,
		string modelCacheDir)
	{
		CatalogModel? nextModel = desiredMode switch
		{
			AppMode.Research => ResolveResearchModel(catalog),
			AppMode.ImageDescription => ResolveVisionModel(catalog),
			_ => null
		};

		if (nextModel is null)
		{
			if (desiredMode == AppMode.ImageDescription)
			{
				PrintImageModeUnavailableMessage(catalog.Models);
			}

			return null;
		}

		if (currentSession is not null && currentSession.Mode == desiredMode && SessionMatchesModel(currentSession, nextModel))
		{
			return currentSession;
		}

		if (currentSession is not null)
		{
			await SafeUnloadModelAsync(currentSession);
			Console.WriteLine("Modelo anterior descarregado.\n");
			AppLog.Info("session", $"Sessao anterior descarregada. mode={currentSession.Mode}, alias={currentSession.Alias}, variantId={currentSession.VariantId}");
		}

		try
		{
			LoadedModelSession nextSession = await LoadModelSessionAsync(nextModel, desiredMode, modelCacheDir);
			Console.WriteLine($"Modo pronto: {GetModeLabel(desiredMode)}\n");
			AppLog.Info("session", $"Sessao pronta. mode={desiredMode}, alias={nextSession.Alias}, variantId={nextSession.VariantId}");
			return nextSession;
		}
		catch (ModelDownloadException ex)
		{
			Console.WriteLine($"Falha ao preparar o modelo: {ex.Message}\n");
			AppLog.Error("session", $"Falha ao preparar sessao para mode={desiredMode}.", ex);
			return null;
		}
		catch (Exception ex)
		{
			Console.WriteLine($"Falha ao preparar o modelo: {ex.Message}\n");
			AppLog.Error("session", $"Falha ao preparar sessao para mode={desiredMode}.", ex);
			return null;
		}
	}

	private static CatalogModel? ResolveResearchModel(CatalogFile catalog)
	{
		CatalogModel? model = ResolveModel(catalog, CurrentDefaultModelAlias, CurrentDefaultVariantId, mustSupportImage: false);
		if (model is not null)
		{
			return model;
		}

		Console.WriteLine($"Modelo configurado '{CurrentDefaultModelAlias}' nao foi encontrado.");
		CatalogModel? fallback = catalog.Models
			.FirstOrDefault(candidate => !SupportsImageInput(candidate) && VariantMatches(candidate, null, PreferredVariantHint))
			?? catalog.Models.FirstOrDefault(candidate => !SupportsImageInput(candidate))
			?? catalog.Models.FirstOrDefault();

		if (fallback is not null)
		{
			Console.WriteLine($"Usando o primeiro modelo disponivel: {GetModelLabel(fallback)}\n");
			AppLog.Warn("model-resolution", $"Modelo default nao encontrado. Fallback para {DescribeModel(fallback)}");
		}

		return fallback;
	}

	private static CatalogModel? ResolveVisionModel(CatalogFile catalog)
	{
		CatalogModel? defaultVision = ResolveModel(catalog, CurrentDefaultModelAlias, CurrentDefaultVariantId, mustSupportImage: true);
		if (defaultVision is not null)
		{
			return defaultVision;
		}

		CatalogModel? detectedVision = catalog.Models
			.Where(SupportsImageInput)
			.OrderByDescending(candidate => VariantMatches(candidate, null, PreferredVariantHint))
			.ThenBy(GetModelLabel, StringComparer.OrdinalIgnoreCase)
			.FirstOrDefault();

		if (detectedVision is not null)
		{
			Console.WriteLine($"Usando modelo vision disponivel: {GetModelLabel(detectedVision)}\n");
			AppLog.Info("model-resolution", $"Modelo vision resolvido automaticamente: {DescribeModel(detectedVision)}");
		}

		return detectedVision;
	}

	private static CatalogModel? ResolveModel(CatalogFile catalog, string alias, string? preferredVariantId, bool mustSupportImage)
	{
		IEnumerable<CatalogModel> candidates = catalog.Models.Where(model =>
			string.Equals(model.Alias, alias, StringComparison.OrdinalIgnoreCase) &&
			(!mustSupportImage || SupportsImageInput(model)));

		CatalogModel? exact = candidates.FirstOrDefault(model => VariantMatches(model, preferredVariantId, PreferredVariantHint));
		if (exact is not null)
		{
			return exact;
		}

		return candidates.FirstOrDefault();
	}

	private static async Task<LoadedModelSession> LoadModelSessionAsync(CatalogModel model, AppMode mode, string modelCacheDir)
	{
		Console.WriteLine($"Variante selecionada: {DescribeModel(model)}");
		AppLog.Info("model-load", $"Iniciando carga de modelo. mode={mode}, model={DescribeModel(model)}");
		await EnsureModelDownloadedAsync(model, modelCacheDir);

		string modelPath = GetLocalFilePath(model, modelCacheDir, "model");
		ModelParams parameters = CreateModelParams(modelPath, model);
		Console.WriteLine("Carregando modelo...");

		LLamaWeights? weights = null;
		LLamaContext? context = null;
		MtmdWeights? clipModel = null;

		try
		{
			weights = await LLamaWeights.LoadFromFileAsync(
				parameters,
				CancellationToken.None,
				new Progress<float>(progress =>
				{
					Console.Write($"\rLoad: {progress * 100:F1}%   ");
				}));

			Console.WriteLine("\rModelo carregado!         ");
			AppLog.Info("model-load", $"Modelo carregado com sucesso: {DescribeModel(model)}");

			if (mode == AppMode.ImageDescription)
			{
				string projectorPath = GetLocalFilePath(model, modelCacheDir, "projector");
				long projectorSize = new FileInfo(projectorPath).Length;
				AppLog.Info("model-load", $"Carregando projector multimodal. path={projectorPath}, sizeBytes={projectorSize}");

				context = weights.CreateContext(parameters, NullLogger.Instance);
				(MtmdWeights mtmdWeights, string mediaMarker) = await LoadMultimodalWeightsAsync(projectorPath, weights);
				clipModel = mtmdWeights;
				var executor = new InteractiveExecutor(context, clipModel, NullLogger.Instance);
				LoadedModelSession session = LoadedModelSession.ForVision(model, weights, context, clipModel, executor, mediaMarker);
				weights = null;
				context = null;
				clipModel = null;
				return session;
			}

			LoadedModelSession textSession = LoadedModelSession.ForText(model, weights, parameters);
			weights = null;
			return textSession;
		}
		catch
		{
			clipModel?.Dispose();
			context?.Dispose();
			weights?.Dispose();
			throw;
		}
	}

	private static ModelParams CreateModelParams(string modelPath, CatalogModel model)
	{
		return new ModelParams(modelPath)
		{
			ContextSize = (uint)(model.ContextSize ?? 4096),
			GpuLayerCount = model.GpuLayerCount ?? DefaultGpuLayerCount(),
			UseMemorymap = true
		};
	}

	private static int DefaultGpuLayerCount()
	{
		return OperatingSystem.IsMacOS() ? 999 : 0;
	}

	private static async Task EnsureModelDownloadedAsync(CatalogModel model, string modelCacheDir)
	{
		Directory.CreateDirectory(GetModelDirectory(model, modelCacheDir));

		foreach (CatalogModelFile file in model.Files)
		{
			string destinationPath = GetLocalFilePath(model, modelCacheDir, file.Kind);
			RemoteFileMetadata metadata = await ResolveRemoteFileMetadataAsync(file);

			if (File.Exists(destinationPath))
			{
				if (await IsCachedFileValidAsync(destinationPath, model, file, metadata))
				{
					AppLog.Info("download", $"Arquivo ja presente em cache: {destinationPath}");
					continue;
				}

				TryDeleteFile(destinationPath);
			}

			Console.WriteLine($"Baixando {file.FileName}...");
			AppLog.Info("download", $"Iniciando download. alias={model.Alias}, kind={file.Kind}, url={file.DownloadUrl}, destination={destinationPath}, expectedBytes={(metadata.SizeBytes?.ToString() ?? "unknown")}, expectedSha256={(metadata.Sha256 ?? "unknown")}");

			try
			{
				await DownloadFileAsync(file.DownloadUrl, destinationPath, metadata);
				AppLog.Info("download", $"Download concluido. alias={model.Alias}, kind={file.Kind}, destination={destinationPath}");
			}
			catch (Exception ex)
			{
				TryDeleteFile(destinationPath);
				TryDeleteFile(destinationPath + ".part");
				AppLog.Error("download", $"Falha no download. alias={model.Alias}, kind={file.Kind}, destination={destinationPath}", ex);
				throw new ModelDownloadException(model.Alias, file.FileName, file.DownloadUrl, ex);
			}
		}
	}

	private static async Task<bool> IsCachedFileValidAsync(string path, CatalogModel model, CatalogModelFile file, RemoteFileMetadata metadata)
	{
		if (metadata.SizeBytes is long expectedBytes)
		{
			long localBytes = new FileInfo(path).Length;
			if (localBytes != expectedBytes)
			{
				AppLog.Warn("download", $"Arquivo em cache com tamanho divergente. alias={model.Alias}, kind={file.Kind}, localBytes={localBytes}, expectedBytes={expectedBytes}, path={path}");
				return false;
			}
		}

		if (!string.IsNullOrWhiteSpace(metadata.Sha256))
		{
			string localSha256 = await ComputeFileSha256Async(path);
			if (!string.Equals(localSha256, metadata.Sha256, StringComparison.OrdinalIgnoreCase))
			{
				AppLog.Warn("download", $"Arquivo em cache com sha256 divergente. alias={model.Alias}, kind={file.Kind}, localSha256={localSha256}, expectedSha256={metadata.Sha256}, path={path}");
				return false;
			}
		}

		return true;
	}

	private static async Task<RemoteFileMetadata> ResolveRemoteFileMetadataAsync(CatalogModelFile file)
	{
		if (file.SizeBytes is not null || !string.IsNullOrWhiteSpace(file.Sha256))
		{
			return new RemoteFileMetadata(file.SizeBytes, file.Sha256);
		}

		RemoteFileMetadata? lfsMetadata = await TryGetHuggingFaceLfsMetadataAsync(file.DownloadUrl);
		if (lfsMetadata is not null)
		{
			return lfsMetadata;
		}

		return new RemoteFileMetadata(await TryGetRemoteFileSizeAsync(file.DownloadUrl), null);
	}

	private static async Task<RemoteFileMetadata?> TryGetHuggingFaceLfsMetadataAsync(string downloadUrl)
	{
		string? rawUrl = TryBuildHuggingFaceRawUrl(downloadUrl);
		if (rawUrl is null)
		{
			return null;
		}

		try
		{
			using HttpResponseMessage response = await HttpClient.GetAsync(rawUrl, HttpCompletionOption.ResponseHeadersRead);
			if (!response.IsSuccessStatusCode)
			{
				AppLog.Warn("download", $"Nao foi possivel carregar o ponteiro LFS do Hugging Face. status={(int)response.StatusCode}, url={rawUrl}");
				return null;
			}

			string pointer = await response.Content.ReadAsStringAsync();
			string? sha256 = null;
			long? sizeBytes = null;

			foreach (string rawLine in pointer.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
			{
				if (rawLine.StartsWith("oid sha256:", StringComparison.OrdinalIgnoreCase))
				{
					sha256 = rawLine["oid sha256:".Length..].Trim().ToLowerInvariant();
				}
				else if (rawLine.StartsWith("size ", StringComparison.OrdinalIgnoreCase) && long.TryParse(rawLine[5..].Trim(), out long parsedSize))
				{
					sizeBytes = parsedSize;
				}
			}

			if (sizeBytes is null && string.IsNullOrWhiteSpace(sha256))
			{
				return null;
			}

			return new RemoteFileMetadata(sizeBytes, sha256);
		}
		catch (Exception ex)
		{
			AppLog.Warn("download", $"Nao foi possivel ler metadados LFS do Hugging Face: {rawUrl}. {ex.Message}");
			return null;
		}
	}

	private static string? TryBuildHuggingFaceRawUrl(string downloadUrl)
	{
		if (!downloadUrl.Contains("huggingface.co", StringComparison.OrdinalIgnoreCase) ||
			!downloadUrl.Contains("/resolve/", StringComparison.OrdinalIgnoreCase))
		{
			return null;
		}

		string normalized = downloadUrl.Split('?', 2)[0];
		return normalized.Replace("/resolve/", "/raw/", StringComparison.OrdinalIgnoreCase);
	}

	private static async Task<long?> TryGetRemoteFileSizeAsync(string url)
	{
		try
		{
			using var request = new HttpRequestMessage(HttpMethod.Head, url);
			using HttpResponseMessage response = await HttpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
			if (!response.IsSuccessStatusCode)
			{
				AppLog.Warn("download", $"HEAD sem sucesso para validacao de tamanho. status={(int)response.StatusCode}, url={url}");
				return null;
			}

			return response.Content.Headers.ContentLength;
		}
		catch (Exception ex)
		{
			AppLog.Warn("download", $"Nao foi possivel consultar o tamanho remoto do arquivo: {url}. {ex.Message}");
			return null;
		}
	}

	private static async Task DownloadFileAsync(string url, string destinationPath, RemoteFileMetadata metadata)
	{
		using HttpResponseMessage response = await HttpClient.GetAsync(url, HttpCompletionOption.ResponseHeadersRead);
		response.EnsureSuccessStatusCode();
		AppLog.Info("download", $"Resposta HTTP recebida. status={(int)response.StatusCode}, url={url}");

		long? totalBytes = response.Content.Headers.ContentLength ?? metadata.SizeBytes;
		string tempPath = destinationPath + ".part";
		TryDeleteFile(tempPath);
		await using Stream input = await response.Content.ReadAsStreamAsync();
		await using FileStream output = File.Create(tempPath);
		using IncrementalHash? sha256 = string.IsNullOrWhiteSpace(metadata.Sha256)
			? null
			: IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

		byte[] buffer = new byte[81920];
		long totalRead = 0;
		int bytesRead;

		while ((bytesRead = await input.ReadAsync(buffer)) > 0)
		{
			await output.WriteAsync(buffer.AsMemory(0, bytesRead));
			sha256?.AppendData(buffer, 0, bytesRead);
			totalRead += bytesRead;

			if (totalBytes is > 0)
			{
				double progress = (double)totalRead / totalBytes.Value * 100;
				Console.Write($"\rDownload: {progress:F1}%   ");
			}
		}

		if (totalBytes is long expected && totalRead != expected)
		{
			throw new IOException($"Download incompleto detectado. bytesRecebidos={totalRead}, bytesEsperados={expected}");
		}

		if (sha256 is not null)
		{
			string computedSha256 = Convert.ToHexString(sha256.GetHashAndReset()).ToLowerInvariant();
			if (!string.Equals(computedSha256, metadata.Sha256, StringComparison.OrdinalIgnoreCase))
			{
				throw new IOException($"Checksum sha256 invalido. sha256Calculado={computedSha256}, sha256Esperado={metadata.Sha256}");
			}
		}

		output.Close();
		if (File.Exists(destinationPath))
		{
			File.Delete(destinationPath);
		}
		File.Move(tempPath, destinationPath);

		Console.WriteLine("\rDownload concluido!      ");
	}

	private static async Task<string> ComputeFileSha256Async(string path)
	{
		await using FileStream stream = File.OpenRead(path);
		byte[] hash = await SHA256.HashDataAsync(stream);
		return Convert.ToHexString(hash).ToLowerInvariant();
	}

	private static void TryDeleteFile(string path)
	{
		try
		{
			if (File.Exists(path))
			{
				File.Delete(path);
			}
		}
		catch
		{
		}
	}

	private static async Task RunResearchWorkflowAsync(LoadedModelSession session)
	{
		Console.WriteLine("Fluxo em 3 etapas carregado (Researcher -> Critic -> Summarizer)\n");
		Console.Write("Digite o tema para pesquisar (ou Enter para voltar ao menu): ");
		string? input = Console.ReadLine()?.Trim();
		AppLog.Info("user-input", $"Tema de pesquisa informado: {input ?? "<null>"}");

		if (string.IsNullOrWhiteSpace(input))
		{
			Console.WriteLine();
			AppLog.Info("workflow-research", "Fluxo de pesquisa cancelado pelo usuario.");
			return;
		}

		Console.WriteLine("\nExecutando fluxo...\n");
		AppLog.Info("workflow-research", $"Fluxo de pesquisa iniciado. tema={input}, model={session.ModelDescription}");

		string research = await session.RunTextAsync(
			"Voce e um pesquisador rigoroso. Busque fatos, dados e ideias sobre o tema. Seja detalhista.",
			input);
		Console.WriteLine("Researcher:");
		Console.WriteLine(research);

		string critique = await session.RunTextAsync(
			"Voce e um critico exigente. Analise a pesquisa, aponte falhas, contradicoes e sugira melhorias.",
			$"Tema: {input}\n\nPesquisa inicial:\n{research}");
		Console.WriteLine("\nCritic:");
		Console.WriteLine(critique);

		string finalSummary = await session.RunTextAsync(
			"Voce e um sintetizador excelente. Produza um resumo claro, objetivo e bem estruturado em portugues brasileiro.",
			$"Tema: {input}\n\nPesquisa:\n{research}\n\nCritica e melhorias:\n{critique}");

		Console.WriteLine("\nRESUMO FINAL:");
		Console.WriteLine(string.IsNullOrWhiteSpace(finalSummary) ? "Sem resultado." : finalSummary);
		Console.WriteLine("\n" + new string('-', 80));
		Console.WriteLine();
		AppLog.Info("workflow-research", $"Fluxo de pesquisa concluido. tema={input}, model={session.ModelDescription}, resumoLength={finalSummary.Length}");
	}

	private static string? PromptImagePath()
	{
		Console.Write("Informe o path da imagem (ou Enter para voltar ao menu): ");
		string? rawPath = Console.ReadLine()?.Trim().Trim('"');
		AppLog.Info("user-input", $"Path de imagem informado: {rawPath ?? "<null>"}");

		if (string.IsNullOrWhiteSpace(rawPath))
		{
			Console.WriteLine();
			AppLog.Info("workflow-image", "Entrada de imagem cancelada pelo usuario.");
			return null;
		}

		string imagePath = Path.GetFullPath(rawPath);
		if (!File.Exists(imagePath))
		{
			Console.WriteLine("Arquivo de imagem nao encontrado.\n");
			AppLog.Warn("workflow-image", $"Arquivo de imagem nao encontrado: {imagePath}");
			return null;
		}

		if (GetImageType(imagePath) is null)
		{
			Console.WriteLine("Formato de imagem nao suportado. Use PNG, JPEG, WEBP ou GIF.\n");
			AppLog.Warn("workflow-image", $"Formato de imagem nao suportado: {imagePath}");
			return null;
		}

		return imagePath;
	}

	private static async Task RunImageDescriptionWorkflowAsync(LoadedModelSession session, string imagePath)
	{
		if (GetImageType(imagePath) is null)
		{
			Console.WriteLine("Formato de imagem nao suportado. Use PNG, JPEG, WEBP ou GIF.\n");
			return;
		}

		Console.WriteLine("\nDescrevendo imagem...\n");
		AppLog.Info("workflow-image", $"Fluxo de descricao de imagem iniciado. path={imagePath}, model={session.ModelDescription}");

		try
		{
			string description = await session.RunVisionAsync(
				"Voce descreve imagens com foco em clareza, objetividade e detalhes uteis em portugues brasileiro.",
				"Descreva esta imagem em portugues brasileiro. Cite os elementos principais, o contexto provavel e detalhes relevantes de forma objetiva.",
				imagePath);

			Console.WriteLine("Descricao da imagem:");
			Console.WriteLine(string.IsNullOrWhiteSpace(description) ? "Sem resultado." : description);
			Console.WriteLine("\n" + new string('-', 80));
			Console.WriteLine();
			AppLog.Info("workflow-image", $"Fluxo de imagem concluido. path={imagePath}, model={session.ModelDescription}, descriptionLength={description.Length}");
		}
		catch (Exception ex) when (IsUnsupportedMultimodalRequest(ex))
		{
			Console.WriteLine("Nao foi possivel enviar a imagem para o modelo atual.");
			Console.WriteLine("Confira se o modelo vision e o projector multimodal do catalogo sao compativeis.\n");
			AppLog.Error("workflow-image", $"Payload multimodal nao suportado para imagePath={imagePath}", ex);
		}
		catch (Exception ex)
		{
			Console.WriteLine("Falha ao descrever a imagem.");
			Console.WriteLine($"Detalhe: {ex.Message}\n");
			AppLog.Error("workflow-image", $"Falha ao descrever imagem. path={imagePath}", ex);
		}
	}

	private static async Task<string> CollectResponseAsync(IAsyncEnumerable<string> chunks)
	{
		var builder = new System.Text.StringBuilder();

		await foreach (string chunk in chunks)
		{
			builder.Append(chunk);
		}

		return builder.ToString().Trim();
	}

	private static string GetModeLabel(AppMode mode)
	{
		return mode switch
		{
			AppMode.Research => "Pesquisar um tema com analise critica e resumo",
			AppMode.ImageDescription => "Descrever uma imagem",
			_ => "Desconhecido"
		};
	}

	private static void PrintImageModeUnavailableMessage(IEnumerable<CatalogModel> availableModels)
	{
		Console.WriteLine("Modo de imagem indisponivel: nenhum modelo com suporte a imagem foi encontrado no catalogo local.");
		Console.WriteLine("Modelos disponiveis no catalogo:");

		foreach (CatalogModel model in availableModels.OrderBy(GetModelLabel, StringComparer.OrdinalIgnoreCase))
		{
			Console.WriteLine($"- {GetModelLabel(model)} (entrada: {model.InputModalities})");
		}

		Console.WriteLine();
	}

	private static string GetModelLabel(CatalogModel model)
	{
		return string.IsNullOrWhiteSpace(model.DisplayName) ? model.Alias : model.DisplayName;
	}

	private static string DescribeModel(CatalogModel model)
	{
		return string.Join(" | ", new[] { model.DisplayName, model.Alias, model.VariantId }.Where(value => !string.IsNullOrWhiteSpace(value)));
	}

	private static bool SupportsImageInput(CatalogModel model)
	{
		return model.InputModalities.Contains("image", StringComparison.OrdinalIgnoreCase)
			&& model.Files.Any(file => string.Equals(file.Kind, "model", StringComparison.OrdinalIgnoreCase))
			&& model.Files.Any(file => string.Equals(file.Kind, "projector", StringComparison.OrdinalIgnoreCase));
	}

	private static bool VariantMatches(CatalogModel model, string? preferredVariantId, string preferredVariantHint)
	{
		if (!string.IsNullOrWhiteSpace(preferredVariantId) &&
			string.Equals(model.VariantId, preferredVariantId, StringComparison.OrdinalIgnoreCase))
		{
			return true;
		}

		return model.VariantId.Contains(preferredVariantHint, StringComparison.OrdinalIgnoreCase)
			|| GetModelLabel(model).Contains(preferredVariantHint, StringComparison.OrdinalIgnoreCase);
	}

	private static bool IsCurrentDefaultModel(CatalogModel model)
	{
		if (!string.Equals(model.Alias, CurrentDefaultModelAlias, StringComparison.OrdinalIgnoreCase))
		{
			return false;
		}

		return string.IsNullOrWhiteSpace(CurrentDefaultVariantId)
			|| string.Equals(model.VariantId, CurrentDefaultVariantId, StringComparison.OrdinalIgnoreCase);
	}

	private static bool SessionMatchesModel(LoadedModelSession session, CatalogModel model)
	{
		return string.Equals(session.Alias, model.Alias, StringComparison.OrdinalIgnoreCase)
			&& string.Equals(session.VariantId, model.VariantId, StringComparison.OrdinalIgnoreCase);
	}

	private static bool HasAllRequiredFiles(CatalogModel model, string modelCacheDir)
	{
		return model.Files.All(file => File.Exists(GetLocalFilePath(model, modelCacheDir, file.Kind)));
	}

	private static string GetModelDirectory(CatalogModel model, string modelCacheDir)
	{
		return Path.Combine(modelCacheDir, SanitizeFileName(model.Alias), SanitizeFileName(model.VariantId));
	}

	private static string GetLocalFilePath(CatalogModel model, string modelCacheDir, string kind)
	{
		CatalogModelFile file = model.Files.First(candidate => string.Equals(candidate.Kind, kind, StringComparison.OrdinalIgnoreCase));
		return Path.Combine(GetModelDirectory(model, modelCacheDir), file.FileName);
	}

	private static string SanitizeFileName(string value)
	{
		foreach (char invalidChar in Path.GetInvalidFileNameChars())
		{
			value = value.Replace(invalidChar, '_');
		}

		return value;
	}

	private static string? GetImageType(string imagePath)
	{
		string extension = Path.GetExtension(imagePath).ToLowerInvariant();
		return extension switch
		{
			".png" => "png",
			".jpg" => "jpeg",
			".jpeg" => "jpeg",
			".webp" => "webp",
			".gif" => "gif",
			_ => null
		};
	}

	private static async Task<(MtmdWeights Weights, string MediaMarker)> LoadMultimodalWeightsAsync(string projectorPath, LLamaWeights textWeights)
	{
		MtmdContextParams mtmdParameters = MtmdContextParams.Default();
		mtmdParameters.UseGpu = false;
		mtmdParameters.NThreads = Math.Max(1, Environment.ProcessorCount);

		MtmdWeights weights = await MtmdWeights.LoadFromFileAsync(projectorPath, textWeights, mtmdParameters);
		string mediaMarker = mtmdParameters.MediaMarker ?? NativeApi.MtmdDefaultMarker() ?? "<media>";
		return (weights, mediaMarker);
	}

	private static bool IsUnsupportedMultimodalRequest(Exception ex)
	{
		Exception? current = ex;

		while (current is not null)
		{
			if (current is NotSupportedException)
			{
				return true;
			}

			if (current.Message.Contains("mtmd", StringComparison.OrdinalIgnoreCase) ||
				current.Message.Contains("llava", StringComparison.OrdinalIgnoreCase) ||
				current.Message.Contains("multimodal", StringComparison.OrdinalIgnoreCase) ||
				current.Message.Contains("projector", StringComparison.OrdinalIgnoreCase))
			{
				return true;
			}

			current = current.InnerException;
		}

		return false;
	}

	private static Task SafeUnloadModelAsync(LoadedModelSession session)
	{
		try
		{
			session.Dispose();
		}
		catch (Exception ex)
		{
			Console.WriteLine($"Nao foi possivel descarregar o modelo: {ex.Message}");
			AppLog.Error("shutdown", "Falha ao descarregar modelo.", ex);
		}

		return Task.CompletedTask;
	}

	private enum AppMode
	{
		Research,
		ImageDescription
	}

	private sealed class LoadedModelSession : IDisposable
	{
		private readonly LLamaWeights _weights;
		private readonly ModelParams? _textModelParams;
		private readonly LLamaContext? _context;
		private readonly MtmdWeights? _clipModel;
		private readonly InteractiveExecutor? _visionExecutor;
		private readonly string? _visionMediaMarker;
		private readonly string _modelDescription;

		private LoadedModelSession(
			AppMode mode,
			CatalogModel model,
			LLamaWeights weights,
			ModelParams? textModelParams,
			LLamaContext? context,
			MtmdWeights? clipModel,
			InteractiveExecutor? visionExecutor,
			string? visionMediaMarker)
		{
			Mode = mode;
			Alias = model.Alias;
			VariantId = model.VariantId;
			_modelDescription = DescribeModel(model);
			_weights = weights;
			_textModelParams = textModelParams;
			_context = context;
			_clipModel = clipModel;
			_visionExecutor = visionExecutor;
			_visionMediaMarker = visionMediaMarker;
			InferenceParams = new InferenceParams
			{
				MaxTokens = model.MaxTokens ?? 512,
				AntiPrompts = ["User:", "Usuario:", "<|user|>"],
				SamplingPipeline = new DefaultSamplingPipeline()
			};
		}

		public AppMode Mode { get; }

		public string Alias { get; }

		public string VariantId { get; }

		public string ModelDescription => _modelDescription;

		public InferenceParams InferenceParams { get; }

		public static LoadedModelSession ForText(CatalogModel model, LLamaWeights weights, ModelParams textModelParams)
		{
			return new LoadedModelSession(AppMode.Research, model, weights, textModelParams, null, null, null, null);
		}

		public static LoadedModelSession ForVision(CatalogModel model, LLamaWeights weights, LLamaContext context, MtmdWeights clipModel, InteractiveExecutor executor, string mediaMarker)
		{
			return new LoadedModelSession(AppMode.ImageDescription, model, weights, null, context, clipModel, executor, mediaMarker);
		}

		public async Task<string> RunTextAsync(string systemPrompt, string userPrompt)
		{
			if (_textModelParams is null)
			{
				throw new InvalidOperationException("Sessao atual nao suporta inferencia de texto.");
			}

			var executor = new StatelessExecutor(_weights, _textModelParams, NullLogger.Instance)
			{
				ApplyTemplate = true,
				SystemMessage = systemPrompt
			};

			return await CollectResponseAsync(executor.InferAsync(userPrompt, InferenceParams));
		}

		public async Task<string> RunVisionAsync(string systemPrompt, string userPrompt, string imagePath)
		{
			if (_visionExecutor is null || _clipModel is null || string.IsNullOrWhiteSpace(_visionMediaMarker))
			{
				throw new InvalidOperationException("Sessao atual nao suporta inferencia multimodal.");
			}

			_visionExecutor.Embeds.Clear();
			_clipModel.ClearMedia();
			_visionExecutor.Embeds.Add(_clipModel.LoadMedia(imagePath));

			string prompt = $"{_visionMediaMarker}\nUSER:\n{systemPrompt}\n\n{userPrompt}\nASSISTANT:\n";

			try
			{
				return await CollectResponseAsync(_visionExecutor.InferAsync(prompt, InferenceParams));
			}
			finally
			{
				_visionExecutor.Embeds.Clear();
				_clipModel.ClearMedia();
			}
		}

		public void Dispose()
		{
			_clipModel?.Dispose();
			_context?.Dispose();
			_weights.Dispose();
		}
	}

	private sealed class CatalogFile
	{
		public int Version { get; set; } = 1;

		public List<CatalogModel> Models { get; set; } = [];
	}

	private sealed class CatalogModel
	{
		public string Alias { get; set; } = string.Empty;

		public string VariantId { get; set; } = string.Empty;

		public string DisplayName { get; set; } = string.Empty;

		public string InputModalities { get; set; } = "text,image,text";

		public int? ContextSize { get; set; }

		public int? GpuLayerCount { get; set; }

		public int? MaxTokens { get; set; }

		public List<CatalogModelFile> Files { get; set; } = [];
	}

	private sealed class CatalogModelFile
	{
		public string Kind { get; set; } = string.Empty;

		public string FileName { get; set; } = string.Empty;

		public string DownloadUrl { get; set; } = string.Empty;

		public long? SizeBytes { get; set; }

		public string? Sha256 { get; set; }
	}

	private sealed record RemoteFileMetadata(long? SizeBytes, string? Sha256);

	private sealed class DefaultModelSelectionFile
	{
		public string? Alias { get; set; }

		public string? VariantId { get; set; }
	}

	private sealed class ModelDownloadException : Exception
	{
		public ModelDownloadException(string alias, string fileName, string url, Exception innerException)
			: base($"modelo '{alias}', arquivo '{fileName}', url '{url}'. {innerException.Message}", innerException)
		{
		}
	}

	private static class AppLog
	{
		private static readonly Lock Sync = new();
		private static string? _logFilePath;

		public static void Initialize(string logsDir, string applicationName)
		{
			string timestamp = DateTimeOffset.Now.ToString("yyyyMMdd-HHmmss");
			_logFilePath = Path.Combine(logsDir, $"{applicationName}-{timestamp}.log");
			Write("INFO", "logging", $"Log inicializado em {_logFilePath}");
		}

		public static void Info(string category, string message)
		{
			Write("INFO", category, message);
		}

		public static void Warn(string category, string message)
		{
			Write("WARN", category, message);
		}

		public static void Error(string category, string message, Exception? exception = null)
		{
			Write("ERROR", category, message, exception);
		}

		private static void Write(string level, string category, string message, Exception? exception = null)
		{
			if (string.IsNullOrWhiteSpace(_logFilePath))
			{
				return;
			}

			string line = $"{DateTimeOffset.Now:O} [{level}] [{category}] {message}";
			if (exception is not null)
			{
				line += Environment.NewLine + exception;
			}

			lock (Sync)
			{
				File.AppendAllText(_logFilePath, line + Environment.NewLine, System.Text.Encoding.UTF8);
			}
		}
	}
}
