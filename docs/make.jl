using Documenter, RealOkuboAlgebras

makedocs(;
    # The git remote here is named "github", not "origin", so Documenter cannot
    # auto-detect it; give it the repository explicitly instead.
    repo = Documenter.Remotes.GitHub("joedoewoe3", "RealOkuboAlgebras.jl"),
    modules = [RealOkuboAlgebras],
    authors = "Joseph Smock",
    sitename = "RealOkuboAlgebras.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://joedoewoe3.github.io/RealOkuboAlgebras.jl",
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo = "github.com/joedoewoe3/RealOkuboAlgebras.jl.git",
    devbranch = "main",
)
