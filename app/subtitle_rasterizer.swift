import CoreGraphics
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers

struct RenderedWord: Codable {
    let text: String
    let active: Bool
}

struct OverlaySpec: Codable {
    let filename: String
    let lines: [[RenderedWord]]
}

let canvasWidth: CGFloat = 1080
let canvasHeight: CGFloat = 1920
let fontSize: CGFloat = 58
let wordSpacing: CGFloat = 16
let lineSpacing: CGFloat = 18
let horizontalPadding: CGFloat = 48
let verticalPadding: CGFloat = 36
let sideMargin: CGFloat = 56
let shadowOffset: CGFloat = 3
let cornerRadius: CGFloat = 18
// Keep glyphs clear of the rounded corners.
let cornerClearance: CGFloat = 12
let boxAnchorY: CGFloat = canvasHeight * 0.34

func textLineWidth(_ words: [RenderedWord], font: CTFont, spacing: CGFloat) -> CGFloat {
    var width: CGFloat = 0
    for (index, word) in words.enumerated() {
        let attributed = NSAttributedString(string: word.text, attributes: [kCTFontAttributeName as NSAttributedString.Key: font])
        let line = CTLineCreateWithAttributedString(attributed)
        width += CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
        if index > 0 { width += spacing }
    }
    // Bold glyphs and the drop-shadow can ink past the advance width.
    return width + shadowOffset
}

func drawWord(
    _ word: RenderedWord,
    context: CGContext,
    font: CTFont,
    x: CGFloat,
    y: CGFloat,
    shadowColor: CGColor,
    textColor: CGColor
) -> CGFloat {
    let attributes: [NSAttributedString.Key: Any] = [
        kCTFontAttributeName as NSAttributedString.Key: font,
        kCTForegroundColorAttributeName as NSAttributedString.Key: textColor,
    ]
    let line = CTLineCreateWithAttributedString(NSAttributedString(string: word.text, attributes: attributes))
    context.textPosition = CGPoint(x: x + shadowOffset, y: y - shadowOffset)
    CTLineDraw(
        CTLineCreateWithAttributedString(NSAttributedString(string: word.text, attributes: [
            kCTFontAttributeName as NSAttributedString.Key: font,
            kCTForegroundColorAttributeName as NSAttributedString.Key: shadowColor,
        ])),
        context
    )
    context.textPosition = CGPoint(x: x, y: y)
    CTLineDraw(line, context)
    return CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
}

func render(_ spec: OverlaySpec, outputDirectory: URL) throws {
    let width = Int(canvasWidth)
    let height = Int(canvasHeight)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { throw NSError(domain: "SubtitleRasterizer", code: 1) }

    context.clear(CGRect(x: 0, y: 0, width: canvasWidth, height: canvasHeight))
    let font = CTFontCreateWithName("Arial-Bold" as CFString, fontSize, nil)
    let ascent = CTFontGetAscent(font)
    let descent = CTFontGetDescent(font)
    let lineCount = max(spec.lines.count, 1)
    // Full ink height of the text block, including drop shadow under the last line.
    let textBlockHeight =
        ascent + descent + shadowOffset + CGFloat(lineCount - 1) * (ascent + descent + lineSpacing)

    let shadow = CGColor(red: 0, green: 0, blue: 0, alpha: 0.95)
    let white = CGColor(red: 1, green: 1, blue: 1, alpha: 1)
    let yellow = CGColor(red: 1, green: 0.82, blue: 0.05, alpha: 1)

    var lineWidths: [CGFloat] = []
    for line in spec.lines {
        lineWidths.append(textLineWidth(line, font: font, spacing: wordSpacing))
    }
    let contentWidth = lineWidths.max() ?? 0
    let maxBoxWidth = canvasWidth - (sideMargin * 2)
    let boxWidth = min(maxBoxWidth, contentWidth + (horizontalPadding * 2))
    let boxHeight = textBlockHeight + (verticalPadding * 2) + (cornerClearance * 2)
    let boxRect = CGRect(
        x: (canvasWidth - boxWidth) / 2,
        y: boxAnchorY - boxHeight / 2,
        width: boxWidth,
        height: boxHeight
    )
    context.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.58))
    context.addPath(CGPath(roundedRect: boxRect, cornerWidth: cornerRadius, cornerHeight: cornerRadius, transform: nil))
    context.fillPath()

    // Center the whole text block inside the padded (and corner-cleared) box.
    let textArea = boxRect.insetBy(
        dx: horizontalPadding,
        dy: verticalPadding + cornerClearance
    )
    let firstBaseline = textArea.maxY - ascent - max(0, (textArea.height - textBlockHeight) / 2)
    let baselineStep = ascent + descent + lineSpacing

    for (lineIndex, line) in spec.lines.enumerated() {
        let lineWidth = min(lineWidths[lineIndex], textArea.width)
        var x = textArea.minX + max(0, (textArea.width - lineWidth) / 2)
        let baseline = firstBaseline - CGFloat(lineIndex) * baselineStep
        for word in line {
            let color = word.active ? yellow : white
            let wordWidth = drawWord(word, context: context, font: font, x: x, y: baseline, shadowColor: shadow, textColor: color)
            x += wordWidth + wordSpacing
        }
    }

    guard let image = context.makeImage() else { throw NSError(domain: "SubtitleRasterizer", code: 2) }
    let outputURL = outputDirectory.appendingPathComponent(spec.filename)
    guard let destination = CGImageDestinationCreateWithURL(outputURL as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "SubtitleRasterizer", code: 3)
    }
    CGImageDestinationAddImage(destination, image, nil)
    if !CGImageDestinationFinalize(destination) { throw NSError(domain: "SubtitleRasterizer", code: 4) }
}

let arguments = CommandLine.arguments
guard arguments.count == 3 else { throw NSError(domain: "SubtitleRasterizer", code: 5) }
let inputURL = URL(fileURLWithPath: arguments[1])
let outputURL = URL(fileURLWithPath: arguments[2], isDirectory: true)
let specs = try JSONDecoder().decode([OverlaySpec].self, from: Data(contentsOf: inputURL))
try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
for spec in specs { try render(spec, outputDirectory: outputURL) }
